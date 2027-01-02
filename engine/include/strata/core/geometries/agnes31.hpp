// include/strata/core/geometries/agnes31.hpp - Agnes 3.1 Flash (qwen4exp): the q4_lite (Qwen4-35B-A3B) shape with
// 48 trunk layers instead of 40, plus the in-file MTP/nextn block (blk.48).  An ordinary qwen4exp GGUF
// (Preyazz/Agnes-3.1-Flash-GGUF, block_count=49, nextn_predict_layers=1).  Take it with -DSTRATA_GEOMETRY_FILE=<this file>.
#pragma once

namespace strata::core {

inline constexpr const char* kGeometryName = "agnes31";
inline constexpr ModelGeometry kCompiledGeometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 48;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_state_size * g.ssm_v_heads;
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.n_mtp_layers = 1;   // blk.48 in the file, not loaded with the trunk
    return g;
}();

}  // namespace strata::core
