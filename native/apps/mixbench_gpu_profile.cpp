// GPU kernel profile of one mixer layer, run through the MLX performance
// profiler (Issue #5, T4.3). The question: which kernels dominate a method's
// forward pass on the GPU? Any registered mixer can be profiled; the YAML
// `gpu_profile` section names it and `methods` carries its settings (D4).
//
// The harness is orchestration only. It wraps one mixer call in the profiler's
// GraphFactory seam (a fresh, unevaluated graph per pass), measures it with the
// profiler's passes, writes an HTML report plus its measurement JSON, then
// prints the kernels that consumed the most GPU compute. The layer is built by
// measured_layer_parameters, the same function the scaling benchmark uses, so a
// profile explains the graph whose slope bench-scaling.yaml fits.
//
// This tool measures exactly one mixer layer, and the config has no key that
// changes that. Kernel shares from it are not a complexity claim.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

// The profiler exposes its measurement API through headers that live in its own
// source tree (the same headers its demo and tools include by bare name). The
// standalone tool project adds that tree to the include path.
#include "graph_factory.h"
#include "json_writer.h"
#include "measurement_document.h"
#include "measurement_file.h"
#include "measurement_session.h"
#include "report_inputs.h"
#include "report_writer.h"
#include "timeline_console.h"

#include "mixbench/command_line.hpp"
#include "mixbench/experiment_config.hpp"
#include "mixbench/gpt2_architecture.hpp"
#include "mixbench/measured_layer.hpp"
#include "mixbench/model_assembly.hpp"
#include "mixbench/named_parameters.hpp"
#include "mixbench/token_mixer.hpp"

namespace mx = mlx::core;

// The profiler's per-node timeline entry, referenced by bare name below.
using mlx_perf::NodeTimeline;

namespace mixbench {
namespace {

// One mixer layer's forward pass, rebuilt unevaluated on every call. The
// profiler asks the factory once per measurement pass (a dozen or more), and
// each ask must be a brand-new graph: evaluation materializes and detaches the
// nodes, so a reused graph would be empty on the second pass.
class MixerForwardGraphFactory : public mlx_perf::GraphFactory {
 public:
  MixerForwardGraphFactory(std::shared_ptr<const TokenMixer> mixer, Gpt2Architecture architecture,
                             NamedParameters parameters, mx::array input, mx::StreamOrDevice stream)
      : mixer_(std::move(mixer)),
        architecture_(std::move(architecture)),
        parameters_(std::move(parameters)),
        input_(std::move(input)),
        stream_(std::move(stream)) {}

  std::vector<mx::array> build_fresh_graph() const override {
    return {mixer_->mix(parameters_, kMeasuredLayerIndex, architecture_, input_, Gpt2ForwardOptions{}, stream_)};
  }

 private:
  std::shared_ptr<const TokenMixer> mixer_;
  Gpt2Architecture architecture_;
  NamedParameters parameters_;
  mx::array input_;
  mx::StreamOrDevice stream_;
};

// A node is any primitive in the timeline; its compute slice is the profiler's
// GPU-measured executor time for that one command buffer.
double node_compute_microseconds(const NodeTimeline& node) { return node.breakdown.compute_microseconds; }

bool uses_more_gpu_compute(const NodeTimeline& first_node, const NodeTimeline& second_node) {
  return node_compute_microseconds(first_node) > node_compute_microseconds(second_node);
}

// The kernels that ate the most GPU time, top first. The profiler times each
// MLX primitive individually, so a "kernel" is one primitive (MatMul, irfft,
// ...); the heaviest ones are the method's hot spots. Prints the top
// `kernel_count` plus the total measured GPU compute.
void print_top_kernels(const mlx_perf::VariantMeasurement& measurement, int kernel_count) {
  std::vector<NodeTimeline> nodes_by_compute = measurement.gpu_timeline.nodes;
  std::sort(nodes_by_compute.begin(), nodes_by_compute.end(), uses_more_gpu_compute);
  const double total_gpu_microseconds = measurement.gpu_timeline.measured_gpu_compute_microseconds;
  const int printed_kernel_count = std::min(kernel_count, static_cast<int>(nodes_by_compute.size()));
  std::cout << "\nTop " << printed_kernel_count << " kernels by GPU compute:\n";
  for (int rank = 0; rank < printed_kernel_count; ++rank) {
    const NodeTimeline& node = nodes_by_compute[rank];
    const mlx_perf::GraphNode* graph_node = node.node;
    const double node_microseconds = node_compute_microseconds(node);
    const double compute_share_percent =
        total_gpu_microseconds > 0.0 ? 100.0 * node_microseconds / total_gpu_microseconds : 0.0;
    std::cout << "  #" << rank << "  " << (graph_node ? graph_node->kernel_name : "(leaf)") << "  "
              << (graph_node ? graph_node->op_name : "-") << "  " << node_microseconds << " us  "
              << compute_share_percent << "%\n";
  }
  std::cout << "\nTotal measured GPU compute: " << total_gpu_microseconds << " us over "
            << measurement.gpu_timeline.gpu_measured_node_count << " nodes.\n";
}

// Write the measurement JSON and the self-contained HTML+DOT report, reporting
// the paths actually written (empty when the directory could not be created).
void write_reports(const mlx_perf::VariantMeasurement& measurement, const GpuProfileConfig& profile) {
  const std::filesystem::path output_path(profile.output_directory);
  std::error_code make_directory_error;
  std::filesystem::create_directories(output_path, make_directory_error);
  if (make_directory_error) {
    std::cerr << "cannot create output directory " << output_path << ": " << make_directory_error.message() << '\n';
    return;
  }

  const std::string file_base = profile.mixer_name;
  const std::string measurement_json = mlx_perf::write_json(mlx_perf::build_measurement_document(measurement));
  mlx_perf::write_measurement_file(measurement, output_path.string(), file_base);

  // ReportInputs holds references into `measurement`, so it is built as an
  // aggregate right here rather than default-constructed and assigned.
  mlx_perf::ReportInputs report_inputs{
      .report_title = profile.report_title,
      .timeline_graph = measurement.timeline_graph,
      .gpu_timeline = measurement.gpu_timeline,
      .serial_telemetry = measurement.serial_telemetry,
      .job_totals = measurement.job_totals,
      .machine_ceilings = measurement.machine_ceilings};
  const mlx_perf::ReportPaths report_paths =
      mlx_perf::write_report(report_inputs, measurement_json, output_path.string(), file_base);

  std::cout << "report: " << output_path.string() << '/' << file_base << ".json\n";
  if (report_paths.is_written) {
    std::cout << "report: " << report_paths.html_path << '\n';
  }
}

// One GPU stream is enough for a single-stream mixer forward; the map the
// profiler needs keys that stream by its index.
std::unordered_map<int, mx::Stream> single_gpu_stream_map() {
  const mx::Stream gpu_stream = mx::default_stream(mx::default_device());
  return {{gpu_stream.index, gpu_stream}};
}

}  // namespace

// The profiler needs the GPU and full float32 matmul like every other app, so
// the compute section is applied first; profiling MLX's default TF32 path would
// explain a different kernel mix than the one the scaling sweep measured.
int run_gpu_profile(const ExperimentConfig& experiment) {
  apply_compute_config(experiment);
  if (experiment.compute.device != ComputeDeviceKind::Gpu) {
    throw std::invalid_argument("the GPU kernel profile needs compute.device: gpu");
  }
  const GpuProfileConfig& profile = require_gpu_profile(experiment);
  const std::shared_ptr<const TokenMixer> mixer = mixer_for_experiment(experiment, profile.mixer_name);
  const mx::Stream stream = mx::default_stream(mx::default_device());
  // layer_count is 1 because the graph holds one mixer call. The vocabulary is
  // GPT-2's only to keep the architecture valid; no embedding runs.
  const Gpt2Architecture architecture{/*vocabulary_size*/ 50257, /*context_length*/ profile.sequence_length,
                                      /*d_model*/ profile.d_model, /*layer_count*/ 1,
                                      /*head_count*/ profile.head_count, /*mlp_width*/ 4 * profile.d_model};
  NamedParameters parameters = measured_layer_parameters(*mixer, architecture, stream);
  mx::array hidden = scaled_normal({1, profile.sequence_length, profile.d_model}, 1.0f, 3, stream);
  std::vector<mx::array> leaves;
  leaves.reserve(parameters.size() + 1);
  for (const auto& [parameter_name, parameter] : parameters) {
    leaves.push_back(parameter);
  }
  leaves.push_back(hidden);
  mx::eval(leaves);  // materialized once, so every profiled pass starts from evaluated leaves
  MixerForwardGraphFactory factory(mixer, architecture, std::move(parameters), std::move(hidden), stream);

  std::cout << "measuring " << profile.mixer_name << " (n=" << profile.sequence_length << ", one layer) on "
            << stream.device.type << " ...\n";
  const mlx_perf::VariantMeasurement measurement =
      mlx_perf::measure_variant(profile.mixer_name, factory, single_gpu_stream_map());
  std::cout << "\n";
  mlx_perf::print_job_summary(measurement.job_totals, measurement.gpu_timeline);
  mlx_perf::print_node_table(measurement.gpu_timeline);
  write_reports(measurement, profile);
  print_top_kernels(measurement, /*kernel_count*/ 15);
  return 0;
}

}  // namespace mixbench

int main(int argc, char** argv) {
  try {
    const auto experiment = mixbench::load_experiment_from_command(argc, argv, std::cerr);
    if (!experiment) {
      return 2;  // bad invocation, not a measurement outcome
    }
    return mixbench::run_gpu_profile(*experiment);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
