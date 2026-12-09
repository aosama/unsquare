#pragma once

#include <mlx/mlx.h>

namespace mixbench {

// KL(teacher || student) between next-token distributions at temperature 1
// (Issue #26, stage B; also the closeness probe of #25, E0.4). Shared so the
// distillation loss and the probe report the same number.
//
// Both log-softmaxes run in float32 whatever the input dtype: the 50257-way
// normalizer of a bfloat16 or float16 logit row loses the small differences the
// divergence is made of. The teacher side is wrapped in stop_gradient, so a
// caller cannot train the teacher by accident.
//
// Logits are (..., vocabulary) with identical shapes. Throws
// std::invalid_argument for a shape mismatch, a rank-0 input or an empty vocabulary.

// Per position: sum_v p_t(v) (log p_t(v) - log p_s(v)), shape (...), with
// the exact-zero-at-equality student gradient carrier for training.
mlx::core::array teacher_student_kl_per_position(const mlx::core::array& teacher_logits,
                                                 const mlx::core::array& student_logits,
                                                 mlx::core::StreamOrDevice stream = {});

// Same value as teacher_student_kl_per_position without the backward-only
// gradient carrier tensors, for validation and probes.
mlx::core::array teacher_student_kl_per_position_inference(const mlx::core::array& teacher_logits,
                                                           const mlx::core::array& student_logits,
                                                           mlx::core::StreamOrDevice stream = {});

// The per-position divergence averaged over every leading position, a scalar.
mlx::core::array mean_teacher_student_kl(const mlx::core::array& teacher_logits, const mlx::core::array& student_logits,
                                         mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
