"""Reject a recorded protocol that the fixed experimental implementation does not execute."""
def validate(cfg):
    fixed = {'status': 'implemented', 'primary_transfer_method': 'soft',
             'training_scope': 'full_official_train', 'validation': False,
             'reconstruction_feeds_power_head': False, 'attention_off_retains_normalization': True,
             'teacher_attention': True, 'shared_hyperparameters_across_farms': True,
             'determinism': 'strict_math_attention_no_tf32',
             'public_teacher_capacity_control': 'same_input_width_with_three_zero_channels',
             'normalization': 'train_window_weighted_float64_moments',
             'neural_fits_per_farm_seed': 12, 'deployment_models_per_farm_seed': 10,
             'statistical_fits_per_farm_seed': 2}
    for key, expected in fixed.items():
        if cfg.get(key) != expected:
            raise ValueError(f'Protocol field {key} does not match the implemented study: expected {expected!r}')
    if cfg['baselines']['hgb_early_stopping'] is not False:
        raise ValueError('Internal validation/early stopping is disabled in this study')
    if cfg['horizon'] != 288:
        raise ValueError('The released full test horizon and horizon feature require 288 steps')
    if set(cfg['privileged_features']) != {'Rotor Speed (rpm)', 'Generator Speed (rpm)', 'Pitch Angle (°)'} or len(cfg['privileged_features']) != 3:
        raise ValueError('This study requires the predeclared three privileged variables')
    for key in ['teacher_epochs', 'student_epochs', 'batch_size', 'stride', 'threads', 'hidden_size']:
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f'Invalid positive integer: {key}')
    for key in ['smooth_l1_weight', 'mse_weight', 'distill_weight', 'regime_weight', 'smooth_weight',
                'feature_weight', 'reconstruction_weight', 'weight_decay']:
        if cfg[key] < 0:
            raise ValueError(f'Invalid negative weight: {key}')
