import os
import time
import json
import warnings
import click
import torch
import dnnlib
from torch_utils import distributed as dist
import training.training_loop
from calculate_metrics import parse_metric_list
import datetime

warnings.filterwarnings('ignore', 'You are using `torch.load` with `weights_only=False`')

#----------------------------------------------------------------------------

def _wait_for_path(path, timeout=300, interval=0.1):
    deadline = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > deadline:
            raise TimeoutError(f'Timed out after {timeout}s waiting for {path}')
        time.sleep(interval)

#----------------------------------------------------------------------------
# Dataset presets: things intrinsic to the data (network shape, sigma_data,
# the sampler used at monitoring time, the LR-schedule family).

dataset_presets = {
    'cifar10': dnnlib.EasyDict(
        sigma_data=0.5,
        phema_stds=[0.050, 0.100, 0.200],
        net_kwargs=dnnlib.EasyDict(
            class_name='training.networks.SongUNet',
            embedding_type='positional',
            encoder_type='standard',
            decoder_type='standard',
            channel_mult_noise=1,
            resample_filter=[1, 1],
            channel_mult=[2, 2, 2],
            attn_resolutions=[16],
            adaptive_double_norm=True,
        ),
        # 2-step consistency sampling for monitoring snapshots.
        sampler_kwargs=dnnlib.EasyDict(
            func_name='training.model.sample',
            n_steps=2,
        ),
        # Default sCM schedule: constant LR, no warm-up.
        lr_scheduler_kwargs=dnnlib.EasyDict(
            func_name='training.schedulers.constant_lr',
        ),
    ),
}

#----------------------------------------------------------------------------
# Configuration presets: everything that defines a particular sCM run on top
# of a dataset preset (optimization budget, sCM-specific knobs, dropout, ...).

config_presets = {
    'scm-cifar10': dnnlib.EasyDict(
        dataset='cifar10',
        cond=True,
        total_nsteps=200_000,
        batch_size=256,
        t_scale=1000,
        p_uncond_labels=0.13,
        channels=128,
        dropout=0.0,
        lr=1e-4,
        max_clip_norm=1.0,
        optimizer_kwargs=dnnlib.EasyDict(
            class_name='torch.optim.RAdam',
            betas=(0.9, 0.99),
            eps=1e-8,
        ),
        # sCM loss knobs (TrigFlow log-normal schedule + paper's tricks).
        P_mean=-1.0,
        P_std=1.4,
        c_norm=0.1,
        warmup_steps=10_000,
        use_tangent_norm=True,
        use_warmup=True,
        use_adaptive_weight=True,
        # Prior weighting on the data term: 1/sigma if True, 1 if False.
        divide_by_sigma=False, # False for stability
        # Precision of the consistency-target / loss computation.
        loss_dtype='float64',
    ),
}

#----------------------------------------------------------------------------
# Setup arguments for training.training_loop.training_loop().

def setup_training_config(preset='scm-cifar10', **opts):
    opts = dnnlib.EasyDict(opts)

    if preset not in config_presets:
        raise click.ClickException(f'Invalid configuration preset "{preset}"')
    config_preset = config_presets[preset]

    dataset_name = config_preset['dataset']
    if dataset_name not in dataset_presets:
        raise click.ClickException(f'Invalid dataset preset "{dataset_name}"')
    dataset_preset = dataset_presets[dataset_name]

    overlap = set(config_preset).intersection(dataset_preset)
    assert not overlap, f'config_preset and dataset_preset share keys: {sorted(overlap)}'

    # Merge presets, then apply CLI overrides (a CLI value of None means "use preset").
    merged = {**dataset_preset, **config_preset}
    for key, value in merged.items():
        if opts.get(key, None) is None:
            opts[key] = value

    if not opts.cond:
        assert opts.p_uncond_labels == 0, '--p-uncond-labels must be 0 when --cond=False'

    c = dnnlib.EasyDict()

    # Dataset and Dataloader.
    c.dataset_kwargs = dnnlib.EasyDict(class_name='training.dataset.ImageFolderDataset', path=opts.data, use_labels=opts.cond, xflip=True)
    try:
        dataset_obj = dnnlib.util.construct_class_by_name(**c.dataset_kwargs)
        dataset_channels = dataset_obj.num_channels
        if c.dataset_kwargs.use_labels and not dataset_obj.has_labels:
            raise click.ClickException('--cond=True, but no labels found in the dataset')
        del dataset_obj # conserve memory
    except IOError as err:
        raise click.ClickException(f'--data: {err}')
    c.data_loader_kwargs = dict(
        class_name='torch.utils.data.DataLoader',
        pin_memory=opts.pin_memory,
        num_workers=opts.num_workers,
        prefetch_factor=opts.prefetch_factor
    )

    # Encoder.
    if dataset_channels == 3:
        c.encoder_kwargs = dnnlib.EasyDict(class_name='training.encoders.StandardRGBEncoder')
    elif dataset_channels == 8:
        c.encoder_kwargs = dnnlib.EasyDict(class_name='training.encoders.StabilityVAEEncoder')
    else:
        raise click.ClickException(f'--data: Unsupported channel count {dataset_channels}')

    # sCM consistency model.
    c.batch_size = opts.batch_size
    # Durations are specified in optimizer steps; the training loop still works
    # in image counts, so convert here (1 step == batch_size images).
    c.total_nimg = opts.total_nsteps * opts.batch_size
    c.model_kwargs = dnnlib.EasyDict(
        class_name='training.model.SCMModel',
        sigma_data=opts.sigma_data,
        t_scale=opts.t_scale,
        net_kwargs=dnnlib.EasyDict(
            **opts.net_kwargs,
            model_channels=opts.channels,
            dropout=opts.dropout,
        ),
        use_fp16=opts.fp16,
    )
    c.ema_kwargs = dict(class_name='training.phema.PowerFunctionEMA', stds=list(opts.phema_stds))
    c.loss_kwargs = dnnlib.EasyDict(
        class_name='training.loss.SCMLoss',
        P_mean=opts.P_mean,
        P_std=opts.P_std,
        c_norm=opts.c_norm,
        warmup_steps=opts.warmup_steps,
        p_uncond=opts.p_uncond_labels,
        use_tangent_norm=opts.use_tangent_norm,
        use_warmup=opts.use_warmup,
        use_adaptive_weight=opts.use_adaptive_weight,
        divide_by_sigma=opts.divide_by_sigma,
        loss_dtype=opts.loss_dtype,
    )
    c.optimizer_kwargs = dnnlib.EasyDict(**opts.optimizer_kwargs)
    c.lr_kwargs = dnnlib.EasyDict(
        **opts.lr_scheduler_kwargs,
        base_lr=opts.lr,
    )
    c.sampler_kwargs = dnnlib.EasyDict(**opts.sampler_kwargs)
    c.max_clip_norm = opts.max_clip_norm

    # Performance-related options.
    c.max_batch_gpu = opts.max_batch_gpu or None
    c.loss_scaling = opts.ls
    c.cudnn_benchmark = opts.bench
    c.force_finite = opts.force_finite

    # I/O-related options. (Intervals are given in optimizer steps.)
    c.status_nimg = opts.status * opts.batch_size if opts.status else None
    c.snapshot_nimg = opts.snapshot * opts.batch_size if opts.snapshot else None
    c.checkpoint_nimg = opts.checkpoint * opts.batch_size if opts.checkpoint else None

    # Eval metrics (FID / FD-DINOv2). (Interval is given in optimizer steps.)
    c.metrics_nimg = opts.metrics * opts.batch_size if opts.metrics else None
    if c.metrics_nimg is not None:
        if not opts.metric_ref:
            raise click.ClickException('--metrics requires --metric-ref')
        if '://' not in opts.metric_ref and not os.path.isfile(opts.metric_ref):
            raise click.ClickException(f'--metric-ref: file not found: {opts.metric_ref}')
        c.metrics_kwargs = dnnlib.EasyDict(
            metrics=parse_metric_list(opts.metric_names),
            ref_path=opts.metric_ref,
            num_samples=opts.metric_num_samples,
            mind_num_samples=opts.mind_num_samples,
            max_batch_size=opts.metric_batch_size,
        )
    else:
        c.metrics_kwargs = None

    c.seed = opts.seed
    return c

#----------------------------------------------------------------------------
# Print training configuration.

def print_training_config(run_dir, pretrained_pkl, teacher_pkl, c):
    dist.print0()
    dist.print0('Training config:')
    dist.print0(json.dumps(c, indent=2))
    dist.print0()
    dist.print0(f'Output directory:        {run_dir}')
    dist.print0(f'Pretrained init weights: {pretrained_pkl}')
    dist.print0(f'Teacher (distillation):  {teacher_pkl}')
    dist.print0(f'Dataset path:            {c.dataset_kwargs.path}')
    dist.print0(f'Class-conditional:       {c.dataset_kwargs.use_labels}')
    dist.print0(f'Number of GPUs:          {dist.get_world_size()}')
    dist.print0(f'Batch size:              {c.batch_size}')
    dist.print0(f'Mixed-precision:         {c.model_kwargs.use_fp16}')
    dist.print0()

#----------------------------------------------------------------------------
# Launch training.

def launch_training(run_dir, pretrained_pkl, teacher_pkl, c):
    options_path = os.path.join(run_dir, 'training_options.json')
    if dist.get_rank() == 0:
        if not os.path.isdir(run_dir):
            dist.print0('Creating output directory...')
            os.makedirs(run_dir)
        with open(options_path, 'wt') as f:
            json.dump(c, f, indent=2)
    else:
        # Wait until rank 0 has created the run directory and written the
        # training options file.
        _wait_for_path(options_path)

    dnnlib.util.Logger(file_name=os.path.join(run_dir, 'log.txt'), file_mode='a', should_flush=True)
    training.training_loop.training_loop(
        run_dir=run_dir,
        pretrained_pkl=pretrained_pkl,
        teacher_pkl=teacher_pkl,
        **c,
    )

#----------------------------------------------------------------------------
# Parse an integer (image count or optimizer-step count) with optional
# power-of-two suffix: 'Ki' = kibi = 2^10, 'Mi' = mebi = 2^20, 'Gi' = gibi = 2^30.

def parse_count(s):
    if isinstance(s, int):
        return s
    if s.endswith('Ki'):
        return int(s[:-2]) << 10
    if s.endswith('Mi'):
        return int(s[:-2]) << 20
    if s.endswith('Gi'):
        return int(s[:-2]) << 30
    return int(s)

#----------------------------------------------------------------------------
# Command line interface.

@click.command()

# Main options.
@click.option('--outdir',           help='Output directory (resumed if exists with checkpoints)', metavar='DIR', type=str, required=True)
@click.option('--data',             help='Path to the dataset', metavar='ZIP|DIR',              type=str, required=True)
@click.option('--pretrained-pkl',   help='Snapshot used to initialize the student weights (e.g. trigflow teacher).',
              metavar='PATH', type=str, default=None)
@click.option('--teacher-pkl',      help='Frozen trigflow teacher used as the sCM distillation target. '
                                         'If unset, sCM is trained from scratch with the analytic v_target.',
              metavar='PATH', type=str, default=None)
@click.option('--preset',           help='Configuration preset', metavar='STR',                 type=str, default='scm-cifar10', show_default=True)

# Hyperparameters. (None by default => use the preset value)
@click.option('--cond',             help='Train class-conditional model', metavar='BOOL',       type=bool, default=None)
@click.option('--total_nsteps',     help='Training duration in optimizer steps', metavar='STEPS', type=parse_count, default=None)
@click.option('--batch-size',       help='Total batch size', metavar='NIMG',                    type=parse_count, default=None)
@click.option('--channels',         help='Channel multiplier', metavar='INT',                   type=click.IntRange(min=64), default=None)
@click.option('--dropout',          help='Dropout probability', metavar='FLOAT',                type=click.FloatRange(min=0, max=1), default=None)
@click.option('--t-scale',          help='Scaling for the t embedding', metavar='FLOAT',        type=click.FloatRange(min=0, min_open=True), default=None)
@click.option('--lr',               help='(Constant) learning rate', metavar='FLOAT',           type=click.FloatRange(min=0, min_open=True), default=None)
@click.option('--max_clip_norm',    help='Max gradient norm for clipping', metavar='FLOAT',     type=click.FloatRange(min=0, min_open=True), default=None)
@click.option('--p-uncond-labels',  help='Prob. of dropping labels for CFG training', metavar='FLOAT', type=click.FloatRange(min=0, max=1), default=None)

# sCM-loss-specific options.
@click.option('--p-mean',           help='Mean of log(sigma) (TrigFlow LogNormal schedule)', metavar='FLOAT', type=float, default=None)
@click.option('--p-std',            help='Std  of log(sigma) (TrigFlow LogNormal schedule)', metavar='FLOAT', type=click.FloatRange(min=0, min_open=True), default=None)
@click.option('--c-norm',           help='Epsilon in tangent-norm denominator', metavar='FLOAT', type=click.FloatRange(min=0), default=None)
@click.option('--warmup-steps',     help='JVP warm-up length in optimizer steps', metavar='INT', type=click.IntRange(min=1), default=None)
@click.option('--use-tangent-norm/--no-tangent-norm', help='Tangent-normalization trick',       default=None)
@click.option('--use-warmup/--no-warmup',             help='Warm-up ramp on the JVP term',     default=None)
@click.option('--use-adaptive-weight/--no-adaptive-weight', help='EDM2-style adaptive logvar weight', default=None)
@click.option('--divide-by-sigma/--no-divide-by-sigma', help='Prior weighting on the data term: keep full 1/sigma if set, scale by sigma_data otherwise', default=None)
@click.option('--loss-dtype',       help='Precision of the consistency-target / loss computation', metavar='STR', type=click.Choice(['float64', 'float32']), default=None)

# Performance-related options.
@click.option('--max-batch-gpu',    help='Limit batch size per GPU', metavar='NIMG',            type=parse_count, default=None, show_default=True)
@click.option('--pin-memory',       help='Use pinned memory in the dataloader', metavar='BOOL', default=True, show_default=True)
@click.option('--num-workers',      help='Number of workers in the dataloader', metavar='INT',  type=int, default=2, show_default=True)
@click.option('--prefetch_factor',  help='Number of batches for each worker', metavar='INT',    type=int, default=2, show_default=True)
@click.option('--fp16/--no-fp16',   help='Mixed-precision training (off by default for sCM: '
                                         'JVP is most stable in fp32)',                         default=False, show_default=True)
@click.option('--ls',               help='Loss scaling', metavar='FLOAT',                       type=click.FloatRange(min=0, min_open=True), default=1, show_default=True)
@click.option('--bench',            help='Enable cuDNN benchmarking', metavar='BOOL',           type=bool, default=True, show_default=True)
@click.option('--force-finite',     help='Zero NaN/Inf gradients before optimizer step',        metavar='BOOL', type=bool, default=True, show_default=True)

# I/O-related options.
@click.option('--status',           help='Interval of status prints (optimizer steps)', metavar='STEPS',     type=parse_count, default='512', show_default=True)
@click.option('--snapshot',         help='Interval of network snapshots (optimizer steps)', metavar='STEPS', type=parse_count, default='32Ki', show_default=True)
@click.option('--checkpoint',       help='Interval of training checkpoints (optimizer steps)', metavar='STEPS', type=parse_count, default='512Ki', show_default=True)

# Eval-metrics-related options.
@click.option('--metrics',          help='Interval of FID/FD-DINOv2/MIND evaluation in optimizer steps. Disabled by default.', metavar='STEPS', type=parse_count, default=None, show_default=True)
@click.option('--metric-names',     help='Comma-separated list of metrics to compute (fid, fd_dinov2, mind, mind_dinov2)', metavar='LIST', type=str, default='fid', show_default=True)
@click.option('--metric-num-samples', help='Number of generated samples for Fréchet metrics (fid, fd_dinov2)', metavar='INT', type=click.IntRange(min=2), default=10000, show_default=True)
@click.option('--mind-num-samples', help='Number of generated samples for MIND metrics (mind, mind_dinov2)', metavar='INT', type=click.IntRange(min=2), default=5000, show_default=True)
@click.option('--metric-ref',       help='Reference statistics .pkl/.npz', metavar='PATH', type=str, default='fid-refs/cifar10.pkl', show_default=True)
@click.option('--metric-batch-size',help='Per-rank batch size for metric sampling/feature extraction', metavar='INT', type=click.IntRange(min=1), default=64, show_default=True)

@click.option('--seed',             help='Random seed', metavar='INT',                          type=int, default=0, show_default=True)
@click.option('-n', '--dry-run',    help='Print training options and exit',                     is_flag=True)


def cmdline(outdir, pretrained_pkl, teacher_pkl, dry_run, **opts):
    torch.multiprocessing.set_start_method('spawn')
    dist.init()
    dist.print0('Setting up training config...')
    # Click hyphenates `--p-mean` to `p_mean` etc.; SCMLoss expects P_mean/P_std.
    if 'p_mean' in opts:
        opts['P_mean'] = opts.pop('p_mean')
    if 'p_std' in opts:
        opts['P_std'] = opts.pop('p_std')
    c = setup_training_config(**opts)

    # If outdir has no timestamp yet, add one.
    # If it already exists (user is resuming), use as-is.
    if os.path.isdir(outdir) and any(f.startswith('training-state-') for f in os.listdir(outdir)):
        run_dir = outdir
        dist.print0(f'Resuming from {run_dir}')

        if pretrained_pkl:
            raise click.ClickException('Cannot use --pretrained-pkl when resuming from an existing run')
        if teacher_pkl:
            # Allow resumes to keep distilling -- the teacher is not a checkpointed
            # piece of state, just a fixed file pointer.
            dist.print0(f'(Resuming with teacher: {teacher_pkl})')
    else:
        # Pick a fresh timestamped run_dir on rank 0 and share it via the filesystem.
        preset_name = opts.get('preset', 'run')
        os.makedirs(outdir, exist_ok=True)
        run_id = os.environ.get('TORCHELASTIC_RUN_ID', os.environ.get('MASTER_PORT', 'default'))
        marker_path = os.path.join(outdir, f'.run_dir.{run_id}')
        if dist.get_rank() == 0:
            now = datetime.datetime.now().strftime("%y%m%d_%H%M%S")
            run_dir = os.path.join(outdir, f'{now}_{preset_name}')
            with open(marker_path, 'wt') as f:
                f.write(run_dir)
        else:
            _wait_for_path(marker_path)
            with open(marker_path, 'rt') as f:
                run_dir = f.read().strip()

    print_training_config(run_dir=run_dir, pretrained_pkl=pretrained_pkl, teacher_pkl=teacher_pkl, c=c)
    if dry_run:
        dist.print0('Dry run; exiting.')
    else:
        launch_training(run_dir=run_dir, pretrained_pkl=pretrained_pkl, teacher_pkl=teacher_pkl, c=c)
    torch.distributed.destroy_process_group()

#----------------------------------------------------------------------------

if __name__ == "__main__":
    cmdline()

#----------------------------------------------------------------------------
