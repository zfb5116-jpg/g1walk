"""Observed-map-only auxiliary MSE, retaining the original full-grid denominator."""
import torch


def observed_height_mse(prediction, target, normalized_actor, execution_mean,
                        execution_scale, validity_start=7353):
    assert prediction.shape == target.shape and prediction.ndim == 2
    rows, columns = prediction.shape
    assert columns == 693 and normalized_actor.shape == (rows, 9006)
    assert validity_start == 423 + 10 * columns
    end = validity_start + columns
    # These frozen buffers invert the actual saved observation normalizer.
    # The selection is measurement provenance, never Critic terrain truth.
    raw_validity = (normalized_actor[:, validity_start:end].detach()
                    * execution_scale[validity_start:end].detach()
                    + execution_mean[validity_start:end].detach())
    observed = torch.isfinite(raw_validity) & (raw_validity > 0.5)
    selected_target = torch.where(observed, target.detach(), torch.zeros_like(target))
    selected_prediction = torch.where(observed, prediction, torch.zeros_like(prediction))
    assert torch.isfinite(selected_target).all() and torch.isfinite(selected_prediction).all()
    loss = (selected_prediction - selected_target).pow(2).mean()
    details = dict(
        mode='actor_current_observed_only_full_denominator_v1',
        observed_cells=int(observed.sum()), total_cells=rows * columns,
        full_batch_rows=rows, height_columns=columns,
        denominator='full_original_minibatch_rows_times_height_columns',
        normalization_by_observed_count=False,
        mask_source='same_actual_normalized_Actor_map_validity_inverted_by_frozen_buffers',
        mask_detached=True, target_detached=True, PPO_rows_or_actions_masked=False,
    )
    return loss, observed, details
