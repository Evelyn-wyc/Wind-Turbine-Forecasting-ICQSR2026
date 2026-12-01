"""Original-protocol factorial and reusable Soft loss decomposition."""
import copy
import torch
from competition_original_extensions import set_attention_off


def fit_core(run, data, starts, args, device):
    original = run.original_model.train_student
    networks, replay = {}, {}
    def fit(student, teacher, loader, ids, options, target_device):
        template = copy.deepcopy(student)
        before, order = run.rng_state(), loader.generator.get_state().clone()
        replay.update(initial_student=copy.deepcopy(student.state_dict()), rng=before, loader_rng=order)
        original(student, teacher, loader, ids, options, target_device)
        after, final_order = run.rng_state(), loader.generator.get_state().clone()
        try:
            for method in ['direct', 'soft']:
                network = set_attention_off(copy.deepcopy(template))
                run.restore_rng(before)
                loader.generator.set_state(order)
                print(f'PHASE core {method} attention_off', flush=True)
                if method == 'direct':
                    run.train_direct(network, loader, ids, options, target_device)
                else:
                    original(network, teacher, loader, ids, options, target_device)
                networks[f'{method}_{"teacher10" if method == "soft" else "no_teacher"}_attention_off'] = network
        finally:
            run.restore_rng(after)
            loader.generator.set_state(final_order)
    run.original_model.train_student = fit
    try:
        teacher, soft, direct, scaler = run.train_pair(data, starts, args, device)
    finally:
        run.original_model.train_student = original
    networks.update(soft_teacher10_attention_on=soft, direct_no_teacher_attention_on=direct)
    return {'teacher10': teacher}, networks, scaler, replay


def build(run, data, args, full, device):
    return run.original_model.TeacherGuidedStatusGatedTCN(
        num_features=len(data.full_cols if full else data.visible_cols), num_turbines=len(data.turbines),
        hidden_size=args.hidden_size, turbine_emb_dim=args.turbine_emb_dim,
        status_emb_dim=args.status_emb_dim, num_regimes=args.num_regimes,
        gate_floor=args.gate_floor, calib_scale_range=args.calib_scale_range,
        calib_bias_range=args.calib_bias_range, residual_range=args.residual_range,
        use_bias_head=args.bias_head).to(device)


def fit_losses(run, data, starts, args, device, source):
    # Only load checkpoints produced locally/by this project's trusted server runner.
    saved = torch.load(source, map_location='cpu', weights_only=False)
    replay = saved['replay']
    teacher = build(run, data, args, True, device)
    teacher.load_state_dict(saved['teachers']['teacher10'])
    full_scaler = run.original_model.fit_scaler(data.train_pack.x_full, starts, args.horizon)
    scaler = run.original_model.fit_scaler(data.train_pack.x_visible, starts, args.horizon)
    for key in ['mean', 'std']:
        if not run.np.array_equal(getattr(scaler, key), saved['scaler'][key]):
            raise ValueError('Core scaler differs; refusing unmatched loss ablation')
    dataset = run.original_model.DistillWindowDataset(data.train_pack, starts, args.horizon, scaler, full_scaler, data.target_scale)
    loader = run.original_model.DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                                          generator=torch.Generator())
    ids = torch.arange(len(data.turbines), device=device)
    networks = {}
    for name in ['power_only', 'regime_only']:
        network = build(run, data, args, False, device)
        network.load_state_dict(replay['initial_student'])
        run.restore_rng(replay['rng'])
        loader.generator.set_state(replay['loader_rng'])
        options = copy.copy(args)
        if name == 'power_only':
            options.regime_weight = 0.
        else:
            options.distill_weight = 0.
        print(f'PHASE loss {name} kd={options.distill_weight} kl={options.regime_weight}', flush=True)
        run.original_model.train_student(network, teacher, loader, ids, options, device)
        networks[f'{name}_teacher10_attention_on'] = network
    # Reference predictions are re-scored from the identical completed core models.
    for name in ['direct_no_teacher_attention_on', 'soft_teacher10_attention_on']:
        network = build(run, data, args, False, device)
        network.load_state_dict(saved['models'][name])
        networks[name] = network
    return {'teacher10': teacher}, networks, scaler, replay
