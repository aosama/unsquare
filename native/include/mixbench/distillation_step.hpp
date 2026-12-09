#pragma once

#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "mixbench/checkpoint.hpp"
#include "mixbench/distillation_config.hpp"
#include "mixbench/distillation_models.hpp"
#include "mixbench/grouped_adamw.hpp"
#include "mixbench/progress_reporter.hpp"

namespace mixbench {

// One optimizer step of a distillation stage: for each micro-batch, the teacher
// signals, then the student loss and its gradient; the gradients are averaged,
// clipped once and applied with grouped AdamW. Only the student changes.
struct DistillationStepRequest {
  const DistillationStageConfig* stage = nullptr;
  const DistillationModel* teacher = nullptr;
  Gpt2ModelSpec student_spec;
  GroupedAdamWStep adamw;
  // Heartbeat between micro-batches; may be null. fraction_complete and
  // detail_prefix describe where the run is.
  ProgressReporter* reporter = nullptr;
  double fraction_complete = 0;
  std::string detail_prefix;
  bool gradient_checkpointing = false;
  bool cpu_optimizer_offload = false;
  mlx::core::Dtype compute_dtype = mlx::core::float32;
};

struct DistillationStepOutcome {
  double mean_loss = 0;                      // unscaled, averaged over micro-batches
  std::vector<double> mean_layer_losses;     // layer_output_matching only
};

// Throws std::invalid_argument for an empty micro-batch list or a request
// without a stage or teacher.
DistillationStepOutcome distillation_optimizer_step(NamedParameters& student_parameters, OptimizerMoments& moments,
                                                    const std::vector<mlx::core::array>& micro_batches,
                                                    const DistillationStepRequest& request,
                                                    mlx::core::StreamOrDevice stream = {});

}  // namespace mixbench
