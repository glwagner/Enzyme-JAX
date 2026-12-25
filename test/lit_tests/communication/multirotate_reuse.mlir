// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{multirotate_custom_call=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// Case 1: MultiRotate on a zero-communication orthogonal sub-slice reuses the
// existing larger MultiRotate on the parent tensor. Neutral result uses the
// narrow operand directly instead of slicing the rotated call.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_orthogonal_subslice(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>) {
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %mr_big:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %mr_small:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  return %mr_big#1, %mr_small#0, %mr_small#1 : tensor<4x112x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @reuse_orthogonal_subslice
// CHECK: %[[S:.+]] = stablehlo.slice %arg0 [0:4, 0:111, 0:112]
// CHECK: %[[MR:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0"
// CHECK-NOT: _SPMDInternalOp_MultiRotate
// CHECK: %[[RS:.+]] = stablehlo.slice %[[MR]]#1 [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK: return %[[MR]]#1, %[[S]], %[[RS]]

// -----

// Case 2: Narrow MultiRotate appears before the wider MultiRotate whose operand
// dominates it, and both resolve through unit-stride slice chains to the same
// root (with relative start 0 on the sharded dim -> zero comm).
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_through_slice_chain_and_hoist(
    %root: tensor<4x126x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x112x112xf32>) {
  %s63 = stablehlo.slice %root [0:4, 6:118, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x126x112xf32>) -> tensor<4x112x112xf32>
  %s64 = stablehlo.slice %root [0:4, 7:119, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x126x112xf32>) -> tensor<4x112x112xf32>
  %s65 = stablehlo.slice %s63 [0:4, 1:112, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %mr_small:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s65) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %mr_big:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s64) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  return %mr_small#1, %mr_small#6, %mr_big#4 : tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x112x112xf32>
}

// CHECK-LABEL: func.func @reuse_through_slice_chain_and_hoist
// CHECK: %[[S64:.+]] = stablehlo.slice %arg0 [0:4, 7:119, 0:112]
// CHECK: %[[MR:.+]]:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[S64]]) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0"
// CHECK-NOT: _SPMDInternalOp_MultiRotate
// CHECK: %[[R1:.+]] = stablehlo.slice %[[MR]]#1 [0:4, 0:111, 0:112]
// CHECK: %[[R6:.+]] = stablehlo.slice %[[MR]]#6 [0:4, 0:111, 0:112]
// CHECK: return %[[R1]], %[[R6]], %[[MR]]#4

// -----

// Case 3: Centered zero-comm sub-slice (4x112x112 at [8:120] inside 4x128x112
// on 2 shards: chunk 64 -> [8:64] and [64:120], 0 rows moved across shards).
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_centered_zero_comm_slice(
    %a: tensor<4x128x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x128x112xf32>) {
  %s = stablehlo.slice %a [0:4, 8:120, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> tensor<4x112x112xf32>
  %mr_small:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %mr_big:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x112xf32>) -> (tensor<4x128x112xf32>, tensor<4x128x112xf32>, tensor<4x128x112xf32>, tensor<4x128x112xf32>, tensor<4x128x112xf32>, tensor<4x128x112xf32>, tensor<4x128x112xf32>)
  return %mr_small#0, %mr_small#6, %mr_big#2 : tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x128x112xf32>
}

// CHECK-LABEL: func.func @reuse_centered_zero_comm_slice
// CHECK: %[[MR:.+]]:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=2,left_amount=3,right_amount=3,bufferize=0"
// CHECK-NOT: _SPMDInternalOp_MultiRotate
// CHECK: %[[R0:.+]] = stablehlo.slice %[[MR]]#0 [0:4, 8:120, 0:112]
// CHECK: %[[R6:.+]] = stablehlo.slice %[[MR]]#6 [0:4, 8:120, 0:112]
// CHECK: return %[[R0]], %[[R6]], %[[MR]]#2

// -----

// Case 4: Same-window MultiRotates with complementary left/right amounts merge
// into one MultiRotate.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @merge_same_window_complementary(
    %a: tensor<4x128x128xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>) {
  %mr_r:4 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=0,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x128xf32>) -> (tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>)
  %mr_r2:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=0,right_amount=2,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x128xf32>) -> (tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>)
  %mr_l:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=2,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x128x128xf32>) -> (tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>)
  return %mr_r#3, %mr_r2#1, %mr_l#0 : tensor<4x128x128xf32>, tensor<4x128x128xf32>, tensor<4x128x128xf32>
}

// CHECK-LABEL: func.func @merge_same_window_complementary
// CHECK: %[[MR:.+]]:6 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=1,left_amount=2,right_amount=3,bufferize=0"
// CHECK-NOT: _SPMDInternalOp_MultiRotate
// CHECK: return %[[MR]]#5, %[[MR]]#3, %[[MR]]#0

// -----

// Case 5: MultiRotate consuming the neutral output of an earlier MultiRotate
// along the same dimension reuses the earlier call, and a neutral-only
// MultiRotate folds to its operand.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_through_neutral_and_fold_neutral_only(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>) {
  %mr1:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  %mr2:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%mr1#3) {backend_config = "dimension=0,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>)
  %mr3:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%mr1#0) {backend_config = "dimension=0,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  return %mr1#2, %mr2#1, %mr3#1 : tensor<16xf32>, tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_through_neutral_and_fold_neutral_only
// CHECK: %[[MR:.+]]:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=0,left_amount=3,right_amount=3,bufferize=0"
// CHECK-NOT: _SPMDInternalOp_MultiRotate
// CHECK: return %[[MR]]#2, %[[MR]]#4, %[[MR]]#0

// -----

// Case 6 (negative): Non-zero-comm orthogonal slice ([1:112] on 112 over 2
// shards shifts row 56 across shards) must NOT fold.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @no_fold_cross_shard_slice(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>) {
  %s = stablehlo.slice %a [0:4, 1:112, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %mr_big:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %mr_small:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  return %mr_big#1, %mr_small#1 : tensor<4x112x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @no_fold_cross_shard_slice
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%{{.+}})

// -----

// Case 7 (negative): Slicing along the rotation dimension changes cyclic
// wrap-around semantics and must NOT fold.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @no_fold_slice_on_rotate_dim(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x112x111xf32>) {
  %s = stablehlo.slice %a [0:4, 0:112, 0:111] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x112x111xf32>
  %mr_big:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %mr_small:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x111xf32>) -> (tensor<4x112x111xf32>, tensor<4x112x111xf32>)
  return %mr_big#1, %mr_small#1 : tensor<4x112x112xf32>, tensor<4x112x111xf32>
}

// CHECK-LABEL: func.func @no_fold_slice_on_rotate_dim
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%{{.+}})

// -----

// Case 8 (negative): Merging a wide shift range from a tiny slice onto a much
// larger tensor would inflate communicated elements (6*100 > 1*100 + 6*4) and
// must NOT fold.
sdy.mesh @mesh = <["x"=2]>
func.func @no_fold_when_halo_bytes_grow(
    %a: tensor<100x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
    -> (tensor<100x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>) {
  %s = stablehlo.slice %a [0:4, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<100x16xf32>) -> tensor<4x16xf32>
  %mr_big:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>]>} : (tensor<100x16xf32>) -> (tensor<100x16xf32>, tensor<100x16xf32>)
  %mr_small:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=1,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>, <@mesh, [{}, {"x"}]>]>} : (tensor<4x16xf32>) -> (tensor<4x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>)
  return %mr_big#0, %mr_small#0, %mr_small#6 : tensor<100x16xf32>, tensor<4x16xf32>, tensor<4x16xf32>
}

// CHECK-LABEL: func.func @no_fold_when_halo_bytes_grow
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0"
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%{{.+}}) {backend_config = "dimension=1,left_amount=3,right_amount=3,bufferize=0"

// -----

// Case 9 (negative): Different bufferize setting must NOT fold.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @no_fold_different_bufferize(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x111x112xf32>) {
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %mr_big:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %mr_small:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=1", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  return %mr_big#1, %mr_small#1 : tensor<4x112x112xf32>, tensor<4x111x112xf32>
}

// CHECK-LABEL: func.func @no_fold_different_bufferize
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0"
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%{{.+}}) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=1"

// -----

// Case 10 (negative): Non-dominating larger operand (defined after the narrow
// MultiRotate) prevents hoisting and must NOT fold.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @no_fold_nondominating_operand(
    %root: tensor<4x126x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x111x112xf32>, tensor<4x112x112xf32>) {
  %s_small = stablehlo.slice %root [0:4, 7:118, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x126x112xf32>) -> tensor<4x111x112xf32>
  %mr_small:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s_small) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %s_big = stablehlo.slice %root [0:4, 7:119, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x126x112xf32>) -> tensor<4x112x112xf32>
  %mr_big:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s_big) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  return %mr_small#1, %mr_big#1 : tensor<4x111x112xf32>, tensor<4x112x112xf32>
}

// CHECK-LABEL: func.func @no_fold_nondominating_operand
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%{{.+}}) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0"
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%{{.+}}) {backend_config = "dimension=2,left_amount=0,right_amount=1,bufferize=0"

// -----

// Case 11 (negative): When slicing a sharded orthogonal dimension and >= 2
// results of the narrow MultiRotate feed cross-shard pads, do NOT fold so XLA's
// CollectivePermuteCSE can union those downstream pad halos across results.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @no_fold_sharded_slice_multiple_pad_users(
    %a: tensor<4x112x112xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>})
    -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>) {
  %cst = stablehlo.constant dense<0.0> : tensor<f32>
  %s = stablehlo.slice %a [0:4, 0:111, 0:112] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> tensor<4x111x112xf32>
  %mr_big:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x112x112xf32>) -> (tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>)
  %mr_small:3 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%s) {backend_config = "dimension=2,left_amount=1,right_amount=1,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>, <@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>) -> (tensor<4x111x112xf32>, tensor<4x111x112xf32>, tensor<4x111x112xf32>)
  %p0 = stablehlo.pad %mr_small#0, %cst, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>, tensor<f32>) -> tensor<4x112x112xf32>
  %p2 = stablehlo.pad %mr_small#2, %cst, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x111x112xf32>, tensor<f32>) -> tensor<4x112x112xf32>
  return %mr_big#0, %p0, %p2 : tensor<4x112x112xf32>, tensor<4x112x112xf32>, tensor<4x112x112xf32>
}

// CHECK-LABEL: func.func @no_fold_sharded_slice_multiple_pad_users
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0)
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%{{.+}})

// -----

// Case 12 (negative): Live MultiRotate outer halo widths are preserved rather
// than trimmed, avoiding halo-width mismatches with sibling MultiRotates.
sdy.mesh @mesh = <["x"=2]>
func.func @no_trim_live_outer_shifts(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<16xf32>, tensor<16xf32>) {
  %mr:7 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%a) {backend_config = "dimension=0,left_amount=3,right_amount=3,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>, tensor<16xf32>)
  return %mr#2, %mr#5 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @no_trim_live_outer_shifts
// CHECK: stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%arg0) {backend_config = "dimension=0,left_amount=3,right_amount=3,bufferize=0"
