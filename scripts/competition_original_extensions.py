"""Controlled extensions; archived submission modules remain unmodified."""
import copy
import torch
from torch import nn
from torch.nn import functional as F


class ZeroAttention(nn.Module):
    def forward(self, query, key, value, **kwargs):
        return torch.zeros_like(query), None


def set_attention_off(network):
    # Remove the whole attention residual + normalization block, retaining TCN h.
    network.farm_attention = ZeroAttention()
    network.attn_norm = nn.Identity()
    return network


def fit_auxiliary(run, network, teacher, loader, ids, args, device, method, indices, weight):
    cache = {}
    def capture_student(module, inputs):
        cache['student'] = inputs[0]
    def capture_teacher(module, inputs):
        cache['teacher'] = inputs[0]
    handles = [network.power_head.register_forward_pre_hook(capture_student)]
    if teacher is not None:
        teacher.eval()
        handles.append(teacher.power_head.register_forward_pre_hook(capture_teacher))
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    try:
        for epoch in range(args.student_epochs):
            network.train()
            total = main_sum = aux_sum = count = 0
            for batch in loader:
                batch = run.original_model.to_device(batch, device)
                out = network(batch['x_visible'], ids, batch['status'], batch['wind'])
                main = run.original_model.power_loss(out['pred'], batch['y'], args.smooth_l1_weight, args.mse_weight)
                main = main + args.smooth_weight * run.original_model.smoothness_loss(out['pred'])
                if method == 'feature':
                    with torch.no_grad():
                        teacher(batch['x_full'], ids, batch['status'], batch['wind'])
                    aux = F.mse_loss(F.normalize(cache['student'], dim=-1), F.normalize(cache['teacher'], dim=-1))
                else:
                    aux = F.smooth_l1_loss(network.reconstruction_head(cache['student']), batch['x_full'][..., indices])
                loss = main + weight * aux
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
                n = batch['y'].numel()
                total += float(loss.detach())*n
                main_sum += float(main.detach())*n
                aux_sum += float(aux.detach())*n
                count += n
            print(f'  {method} epoch {epoch+1}/{args.student_epochs} loss={total/count:.6f} main={main_sum/count:.6f} aux={aux_sum/count:.6f}', flush=True)
    finally:
        for handle in handles:
            handle.remove()


def train_suite(run, data, starts, args, device, extended_epochs=20, feature_weight=.1, reconstruction_weight=.1):
    """Preserve original Soft10, Direct and cross-farm RNG progression exactly."""
    original_teacher_fit = run.original_model.train_teacher
    original_student_fit = run.original_model.train_student
    networks, teachers = {}, {}
    indices = [i for i, name in enumerate(data.full_cols) if name not in data.visible_cols]
    if not indices:
        raise ValueError('No Teacher-exclusive reconstruction targets')

    def teacher_fit(teacher, loader, ids, options, target_device):
        extended = copy.deepcopy(teacher)
        before, order = run.rng_state(), loader.generator.get_state().clone()
        original_teacher_fit(teacher, loader, ids, options, target_device)
        after, final_order = run.rng_state(), loader.generator.get_state().clone()
        run.restore_rng(before)
        loader.generator.set_state(order)
        ext = copy.copy(options)
        ext.teacher_epochs = extended_epochs
        print(f'PHASE teacher_epochs teacher={extended_epochs}', flush=True)
        try:
            original_teacher_fit(extended, loader, ids, ext, target_device)
        finally:
            run.restore_rng(after)
            loader.generator.set_state(final_order)
        teachers['teacher20'] = extended

    def student_fit(student, teacher, loader, ids, options, target_device):
        template = copy.deepcopy(student)
        before, order = run.rng_state(), loader.generator.get_state().clone()
        print('PHASE reference soft_teacher10_attention_on', flush=True)
        original_student_fit(student, teacher, loader, ids, options, target_device)
        after, final_order = run.rng_state(), loader.generator.get_state().clone()
        teachers['teacher10'] = teacher
        # Direct/on and Soft10/on are supplied by the unmodified paired runner.
        plan = [('soft', 'teacher20', True)]
        plan += [('feature', t, True) for t in ['teacher10', 'teacher20']]
        plan += [('reconstruction', None, True), ('direct', None, False)]
        plan += [(m, t, False) for m in ['soft', 'feature'] for t in ['teacher10', 'teacher20']]
        plan += [('reconstruction', None, False)]
        try:
            for method, teacher_name, attention in plan:
                network = copy.deepcopy(template)
                if not attention:
                    set_attention_off(network)
                if method == 'reconstruction':
                    run.restore_rng(before)
                    h = options.hidden_size
                    network.reconstruction_head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, len(indices))).to(target_device)
                run.restore_rng(before)
                loader.generator.set_state(order)
                name = f'{method}_{teacher_name or "no_teacher"}_attention_{"on" if attention else "off"}'
                print(f'PHASE extension {name}', flush=True)
                guide = teachers[teacher_name] if teacher_name else None
                if method == 'soft':
                    original_student_fit(network, guide, loader, ids, options, target_device)
                elif method == 'direct':
                    run.train_direct(network, loader, ids, options, target_device)
                else:
                    fit_auxiliary(run, network, guide, loader, ids, options, target_device, method, indices,
                                  feature_weight if method == 'feature' else reconstruction_weight)
                networks[name] = network
        finally:
            run.restore_rng(after)
            loader.generator.set_state(final_order)

    run.original_model.train_teacher = teacher_fit
    run.original_model.train_student = student_fit
    try:
        teacher, soft, direct, scaler = run.train_pair(data, starts, args, device)
    finally:
        run.original_model.train_teacher = original_teacher_fit
        run.original_model.train_student = original_student_fit
    networks['soft_teacher10_attention_on'] = soft
    networks['direct_no_teacher_attention_on'] = direct
    return teachers, networks, scaler
