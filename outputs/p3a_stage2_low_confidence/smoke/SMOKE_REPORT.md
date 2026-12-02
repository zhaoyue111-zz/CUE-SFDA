# P3a Stage2 Real Data Smoke

Each method restored the historical iteration-300 checkpoint and completed one real-data optimizer update. The smoke checked R/U partitioning, padding exclusion, finite nonzero gradients, and low-confidence supervision. The full 300-iteration stage-two runs are separate.

```json
{
  "checkpoint": "/home/ubuntu/zy/pythoncode/sfda/CUE-SFDA-Stage1/outputs/ema_self_training/P3a/checkpoints/iteration_000300.pt",
  "checkpoint_iteration": 300,
  "case": "0011024068.nii.gz",
  "methods": [
    {
      "method": "S0",
      "case_id": "0011024068.nii.gz",
      "partner_case_id": "0010325750.nii.gz",
      "patches": 9,
      "effective_patches": 6,
      "skipped_patches": 3,
      "raw_foreground_voxels": 51958,
      "reliable_foreground_voxels": 32548,
      "loss": 4.800939132769902,
      "loss_high": 4.800939132769902,
      "loss_low": 0.0,
      "balanced_bce_high": 3.9931015421946845,
      "dice_high": 0.8078376154104868,
      "low_patch_voxels": 0,
      "low_unique_spatial_voxels": 0,
      "low_skipped_by_p3a_gate_voxels": 0,
      "low_direction_a_voxels": 0,
      "low_direction_b_voxels": 0,
      "s3_needs_up": 0,
      "s3_needs_down": 0,
      "s3_in_interval": 0,
      "optimizer_step_executed": 1,
      "amp_overflow_skips": 0,
      "successful_optimizer_steps": 237,
      "ema_updated": 0,
      "ema_update_count": 2,
      "gradient_norm_before_clipping": 5.03405237197876,
      "student_probability_min": 0.0,
      "student_probability_max": 1.0,
      "gpu_peak_allocated_bytes": 6923374592,
      "cpu_maxrss_bytes": 4956987392,
      "gradient_norm": 0.9999998211860657,
      "gradient_finite": true,
      "s2_fn_mask_voxels": 1170,
      "s2_fp_mask_voxels": 142,
      "s2_reference_audit": {
        "case_id": "0011024068.nii.gz",
        "case_rf_fallback_components": 61,
        "components_without_references": 0,
        "feature_cache_channels": 32,
        "feature_cache_vectors": 89597,
        "gt_used": false,
        "image_view_count": 10,
        "image_views_include_original": false,
        "interval_width_mean_ub": 0.4362214505672455,
        "interval_width_mean_uf": 0.7216483950614929,
        "model_checkpoint": {
          "exists": true,
          "mtime_ns": 1778555868000000000,
          "path": "/home/ubuntu/zy/pythoncode/sfda/VoxTell_from_disk/model/checkpoint_final.pth",
          "size": 1774589029
        },
        "padded_shape": [
          192,
          298,
          376
        ],
        "patch_size": [
          192,
          192,
          192
        ],
        "prompt_view_count": 4,
        "prompt_views_include_original": true,
        "prompts": [
          "liver cancer",
          "liver tumor",
          "HCC",
          "hepatocellular carcinoma"
        ],
        "reference_k_max": 4096,
        "reference_k_min": 1,
        "reliable_voxels": 2770737,
        "roi_shape": [
          25,
          298,
          376
        ],
        "roi_slicer": [
          [
            83,
            108
          ],
          [
            0,
            298
          ],
          [
            0,
            376
          ]
        ],
        "s1_fn_voxels": 821,
        "s1_fp_voxels": 862,
        "s2_fn_voxels": 1170,
        "s2_fp_voxels": 142,
        "s4_fn_by_aux_prompt": [
          916,
          486,
          357
        ],
        "s4_fp_by_aux_prompt": [
          939,
          239,
          228
        ],
        "spacing": [
          7.799999713897705,
          0.9895833134651184,
          0.9895833134651184
        ],
        "tile_step_size": 0.5,
        "ub_voxels": 26284,
        "uf_voxels": 4179,
        "uncertain_voxels": 30463
      }
    },
    {
      "method": "S1",
      "case_id": "0011024068.nii.gz",
      "partner_case_id": "0010325750.nii.gz",
      "patches": 9,
      "effective_patches": 6,
      "skipped_patches": 3,
      "raw_foreground_voxels": 51958,
      "reliable_foreground_voxels": 32548,
      "loss": 9.77020318309466,
      "loss_high": 4.843241681655248,
      "loss_low": 4.926961505164702,
      "balanced_bce_high": 4.034381943444411,
      "dice_high": 0.8088597257932028,
      "low_patch_voxels": 8037,
      "low_unique_spatial_voxels": 1683,
      "low_skipped_by_p3a_gate_voxels": 372,
      "low_direction_a_voxels": 4552,
      "low_direction_b_voxels": 3485,
      "s3_needs_up": 0,
      "s3_needs_down": 0,
      "s3_in_interval": 0,
      "optimizer_step_executed": 1,
      "amp_overflow_skips": 0,
      "successful_optimizer_steps": 237,
      "ema_updated": 0,
      "ema_update_count": 2,
      "gradient_norm_before_clipping": 10.34752368927002,
      "student_probability_min": 0.0,
      "student_probability_max": 1.0,
      "gpu_peak_allocated_bytes": 6982833152,
      "cpu_maxrss_bytes": 5502537728,
      "gradient_norm": 0.9999998807907104,
      "gradient_finite": true,
      "s2_fn_mask_voxels": 1170,
      "s2_fp_mask_voxels": 142,
      "s2_reference_audit": {
        "case_id": "0011024068.nii.gz",
        "case_rf_fallback_components": 61,
        "components_without_references": 0,
        "feature_cache_channels": 32,
        "feature_cache_vectors": 89597,
        "gt_used": false,
        "image_view_count": 10,
        "image_views_include_original": false,
        "interval_width_mean_ub": 0.4362214505672455,
        "interval_width_mean_uf": 0.7216483950614929,
        "model_checkpoint": {
          "exists": true,
          "mtime_ns": 1778555868000000000,
          "path": "/home/ubuntu/zy/pythoncode/sfda/VoxTell_from_disk/model/checkpoint_final.pth",
          "size": 1774589029
        },
        "padded_shape": [
          192,
          298,
          376
        ],
        "patch_size": [
          192,
          192,
          192
        ],
        "prompt_view_count": 4,
        "prompt_views_include_original": true,
        "prompts": [
          "liver cancer",
          "liver tumor",
          "HCC",
          "hepatocellular carcinoma"
        ],
        "reference_k_max": 4096,
        "reference_k_min": 1,
        "reliable_voxels": 2770737,
        "roi_shape": [
          25,
          298,
          376
        ],
        "roi_slicer": [
          [
            83,
            108
          ],
          [
            0,
            298
          ],
          [
            0,
            376
          ]
        ],
        "s1_fn_voxels": 821,
        "s1_fp_voxels": 862,
        "s2_fn_voxels": 1170,
        "s2_fp_voxels": 142,
        "s4_fn_by_aux_prompt": [
          916,
          486,
          357
        ],
        "s4_fp_by_aux_prompt": [
          939,
          239,
          228
        ],
        "spacing": [
          7.799999713897705,
          0.9895833134651184,
          0.9895833134651184
        ],
        "tile_step_size": 0.5,
        "ub_voxels": 26284,
        "uf_voxels": 4179,
        "uncertain_voxels": 30463
      }
    },
    {
      "method": "S2",
      "case_id": "0011024068.nii.gz",
      "partner_case_id": "0010325750.nii.gz",
      "patches": 9,
      "effective_patches": 6,
      "skipped_patches": 3,
      "raw_foreground_voxels": 51958,
      "reliable_foreground_voxels": 32548,
      "loss": 10.726626952489218,
      "loss_high": 4.865564713875453,
      "loss_low": 5.861062208811442,
      "balanced_bce_high": 4.059042093654473,
      "dice_high": 0.8065226078033447,
      "low_patch_voxels": 5537,
      "low_unique_spatial_voxels": 1310,
      "low_skipped_by_p3a_gate_voxels": 290,
      "low_direction_a_voxels": 4955,
      "low_direction_b_voxels": 582,
      "s3_needs_up": 0,
      "s3_needs_down": 0,
      "s3_in_interval": 0,
      "optimizer_step_executed": 1,
      "amp_overflow_skips": 0,
      "successful_optimizer_steps": 237,
      "ema_updated": 0,
      "ema_update_count": 2,
      "gradient_norm_before_clipping": 13.65452766418457,
      "student_probability_min": 0.0,
      "student_probability_max": 1.0,
      "gpu_peak_allocated_bytes": 6982833152,
      "cpu_maxrss_bytes": 5624991744,
      "gradient_norm": 0.9999998211860657,
      "gradient_finite": true,
      "s2_fn_mask_voxels": 1170,
      "s2_fp_mask_voxels": 142,
      "s2_reference_audit": {
        "case_id": "0011024068.nii.gz",
        "case_rf_fallback_components": 61,
        "components_without_references": 0,
        "feature_cache_channels": 32,
        "feature_cache_vectors": 89597,
        "gt_used": false,
        "image_view_count": 10,
        "image_views_include_original": false,
        "interval_width_mean_ub": 0.4362214505672455,
        "interval_width_mean_uf": 0.7216483950614929,
        "model_checkpoint": {
          "exists": true,
          "mtime_ns": 1778555868000000000,
          "path": "/home/ubuntu/zy/pythoncode/sfda/VoxTell_from_disk/model/checkpoint_final.pth",
          "size": 1774589029
        },
        "padded_shape": [
          192,
          298,
          376
        ],
        "patch_size": [
          192,
          192,
          192
        ],
        "prompt_view_count": 4,
        "prompt_views_include_original": true,
        "prompts": [
          "liver cancer",
          "liver tumor",
          "HCC",
          "hepatocellular carcinoma"
        ],
        "reference_k_max": 4096,
        "reference_k_min": 1,
        "reliable_voxels": 2770737,
        "roi_shape": [
          25,
          298,
          376
        ],
        "roi_slicer": [
          [
            83,
            108
          ],
          [
            0,
            298
          ],
          [
            0,
            376
          ]
        ],
        "s1_fn_voxels": 821,
        "s1_fp_voxels": 862,
        "s2_fn_voxels": 1170,
        "s2_fp_voxels": 142,
        "s4_fn_by_aux_prompt": [
          916,
          486,
          357
        ],
        "s4_fp_by_aux_prompt": [
          939,
          239,
          228
        ],
        "spacing": [
          7.799999713897705,
          0.9895833134651184,
          0.9895833134651184
        ],
        "tile_step_size": 0.5,
        "ub_voxels": 26284,
        "uf_voxels": 4179,
        "uncertain_voxels": 30463
      }
    },
    {
      "method": "S3",
      "case_id": "0011024068.nii.gz",
      "partner_case_id": "0010325750.nii.gz",
      "patches": 9,
      "effective_patches": 6,
      "skipped_patches": 3,
      "raw_foreground_voxels": 51958,
      "reliable_foreground_voxels": 32548,
      "loss": 4.821618805329005,
      "loss_high": 4.782528728246689,
      "loss_low": 0.03909012178579966,
      "balanced_bce_high": 3.975639666120211,
      "dice_high": 0.8068890968958536,
      "low_patch_voxels": 122430,
      "low_unique_spatial_voxels": 30203,
      "low_skipped_by_p3a_gate_voxels": 9196,
      "low_direction_a_voxels": 19034,
      "low_direction_b_voxels": 103396,
      "s3_needs_up": 72248,
      "s3_needs_down": 12084,
      "s3_in_interval": 38098,
      "optimizer_step_executed": 1,
      "amp_overflow_skips": 0,
      "successful_optimizer_steps": 237,
      "ema_updated": 0,
      "ema_update_count": 2,
      "gradient_norm_before_clipping": 5.128093242645264,
      "student_probability_min": 0.0,
      "student_probability_max": 1.0,
      "gpu_peak_allocated_bytes": 7033918464,
      "cpu_maxrss_bytes": 5625270272,
      "gradient_norm": 1.0,
      "gradient_finite": true,
      "s2_fn_mask_voxels": 1170,
      "s2_fp_mask_voxels": 142,
      "s2_reference_audit": {
        "case_id": "0011024068.nii.gz",
        "case_rf_fallback_components": 61,
        "components_without_references": 0,
        "feature_cache_channels": 32,
        "feature_cache_vectors": 89597,
        "gt_used": false,
        "image_view_count": 10,
        "image_views_include_original": false,
        "interval_width_mean_ub": 0.4362214505672455,
        "interval_width_mean_uf": 0.7216483950614929,
        "model_checkpoint": {
          "exists": true,
          "mtime_ns": 1778555868000000000,
          "path": "/home/ubuntu/zy/pythoncode/sfda/VoxTell_from_disk/model/checkpoint_final.pth",
          "size": 1774589029
        },
        "padded_shape": [
          192,
          298,
          376
        ],
        "patch_size": [
          192,
          192,
          192
        ],
        "prompt_view_count": 4,
        "prompt_views_include_original": true,
        "prompts": [
          "liver cancer",
          "liver tumor",
          "HCC",
          "hepatocellular carcinoma"
        ],
        "reference_k_max": 4096,
        "reference_k_min": 1,
        "reliable_voxels": 2770737,
        "roi_shape": [
          25,
          298,
          376
        ],
        "roi_slicer": [
          [
            83,
            108
          ],
          [
            0,
            298
          ],
          [
            0,
            376
          ]
        ],
        "s1_fn_voxels": 821,
        "s1_fp_voxels": 862,
        "s2_fn_voxels": 1170,
        "s2_fp_voxels": 142,
        "s4_fn_by_aux_prompt": [
          916,
          486,
          357
        ],
        "s4_fp_by_aux_prompt": [
          939,
          239,
          228
        ],
        "spacing": [
          7.799999713897705,
          0.9895833134651184,
          0.9895833134651184
        ],
        "tile_step_size": 0.5,
        "ub_voxels": 26284,
        "uf_voxels": 4179,
        "uncertain_voxels": 30463
      }
    },
    {
      "method": "S4",
      "case_id": "0011024068.nii.gz",
      "partner_case_id": "0010325750.nii.gz",
      "patches": 9,
      "effective_patches": 6,
      "skipped_patches": 3,
      "raw_foreground_voxels": 51958,
      "reliable_foreground_voxels": 32548,
      "loss": 9.818143486976624,
      "loss_high": 4.8281738211711245,
      "loss_low": 4.989969730377197,
      "balanced_bce_high": 4.018642261624336,
      "dice_high": 0.8095315794150034,
      "low_patch_voxels": 8944,
      "low_unique_spatial_voxels": 1855,
      "low_skipped_by_p3a_gate_voxels": 5824,
      "low_direction_a_voxels": 5158,
      "low_direction_b_voxels": 3786,
      "s3_needs_up": 0,
      "s3_needs_down": 0,
      "s3_in_interval": 0,
      "optimizer_step_executed": 1,
      "amp_overflow_skips": 0,
      "successful_optimizer_steps": 237,
      "ema_updated": 0,
      "ema_update_count": 2,
      "gradient_norm_before_clipping": 10.349700927734375,
      "student_probability_min": 0.0,
      "student_probability_max": 0.9999998807907104,
      "gpu_peak_allocated_bytes": 7152228352,
      "cpu_maxrss_bytes": 5625712640,
      "gradient_norm": 0.9999998807907104,
      "gradient_finite": true,
      "s2_fn_mask_voxels": 1170,
      "s2_fp_mask_voxels": 142,
      "s2_reference_audit": {
        "case_id": "0011024068.nii.gz",
        "case_rf_fallback_components": 61,
        "components_without_references": 0,
        "feature_cache_channels": 32,
        "feature_cache_vectors": 89597,
        "gt_used": false,
        "image_view_count": 10,
        "image_views_include_original": false,
        "interval_width_mean_ub": 0.4362214505672455,
        "interval_width_mean_uf": 0.7216483950614929,
        "model_checkpoint": {
          "exists": true,
          "mtime_ns": 1778555868000000000,
          "path": "/home/ubuntu/zy/pythoncode/sfda/VoxTell_from_disk/model/checkpoint_final.pth",
          "size": 1774589029
        },
        "padded_shape": [
          192,
          298,
          376
        ],
        "patch_size": [
          192,
          192,
          192
        ],
        "prompt_view_count": 4,
        "prompt_views_include_original": true,
        "prompts": [
          "liver cancer",
          "liver tumor",
          "HCC",
          "hepatocellular carcinoma"
        ],
        "reference_k_max": 4096,
        "reference_k_min": 1,
        "reliable_voxels": 2770737,
        "roi_shape": [
          25,
          298,
          376
        ],
        "roi_slicer": [
          [
            83,
            108
          ],
          [
            0,
            298
          ],
          [
            0,
            376
          ]
        ],
        "s1_fn_voxels": 821,
        "s1_fp_voxels": 862,
        "s2_fn_voxels": 1170,
        "s2_fp_voxels": 142,
        "s4_fn_by_aux_prompt": [
          916,
          486,
          357
        ],
        "s4_fp_by_aux_prompt": [
          939,
          239,
          228
        ],
        "spacing": [
          7.799999713897705,
          0.9895833134651184,
          0.9895833134651184
        ],
        "tile_step_size": 0.5,
        "ub_voxels": 26284,
        "uf_voxels": 4179,
        "uncertain_voxels": 30463
      }
    }
  ],
  "r_u_disjoint": true,
  "padding_excluded": true,
  "s2_sparse_features": true,
  "full_training_started": false
}
```
