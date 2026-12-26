// RUN: enzymexlamlir-opt %s --affine-cfg --canonicalize --cse --split-input-file | FileCheck %s

// Dominating llvm.intr.assume(ult(k - 1, 4)) lets AffineCFG delinearize
// (arg3 + index_cast((k - 1) * 1188)) over shape <4x22x54> with zero runtime
// division/remainder on k.
func.func @square_level_assumed(%dst: memref<4x22x54xf64>,
                                %src: memref<4x22x54xf64>,
                                %kbuf: memref<1xi64>) {
  %c54 = arith.constant 54 : index
  %c22 = arith.constant 22 : index
  %c-1_i64 = arith.constant -1 : i64
  %c4_i64 = arith.constant 4 : i64
  %c1188_i64 = arith.constant 1188 : i64
  affine.parallel (%arg3) = (0) to (1188) {
    %k = affine.load %kbuf[0] : memref<1xi64>
    %k0 = arith.addi %k, %c-1_i64 : i64
    %cond = arith.cmpi ult, %k0, %c4_i64 : i64
    llvm.intr.assume %cond : i1
    %koff = arith.muli %k0, %c1188_i64 : i64
    %koff_idx = arith.index_cast %koff : i64 to index
    %flat = arith.addi %arg3, %koff_idx : index
    %i = arith.remui %flat, %c54 : index
    %q0 = arith.divui %flat, %c54 : index
    %j = arith.remui %q0, %c22 : index
    %lev = arith.divui %q0, %c22 : index
    %v = memref.load %src[%lev, %j, %i] : memref<4x22x54xf64>
    %sq = arith.mulf %v, %v : f64
    memref.store %sq, %dst[%lev, %j, %i] : memref<4x22x54xf64>
  }
  return
}

// CHECK-LABEL: func.func @square_level_assumed
// CHECK: affine.parallel (%[[J:.*]], %[[I:.*]]) = (0, 0) to (22, 54)
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: %[[K:.*]] = affine.load %arg2[0]
// CHECK: %[[K0:.*]] = arith.addi %[[K]], %c-1_i64
// CHECK: %[[KIDX:.*]] = arith.index_cast %[[K0]] : i64 to index
// CHECK: memref.load %arg1[%[[KIDX]], %[[J]], %[[I]]]
// CHECK: memref.store %{{.*}}, %arg0[%[[KIDX]], %[[J]], %[[I]]]

// -----

// Yin-Yang halo-fill shape with reassociated -1 inside affine.apply:
// assume(ult(di - 1, 54)) and assume(ult(dj - 1, 22)) prove di in [1, 54] and
// dj - 1 in [0, 21], eliminating all divui/remui and leaving %k untouched.
#map_m1 = affine_map<(d0) -> (d0 * 1188 - 1)>
func.func @halo_fill_assumed(%src: memref<8x22x54xf64>,
                             %out: memref<8x100xf64>,
                             %di_buf: memref<100xi64>,
                             %dj_buf: memref<100xi64>) {
  %c54 = arith.constant 54 : index
  %c22 = arith.constant 22 : index
  %c-1_i64 = arith.constant -1 : i64
  %c54_i64 = arith.constant 54 : i64
  %c22_i64 = arith.constant 22 : i64
  affine.parallel (%k, %n) = (0, 0) to (8, 100) {
    %di = affine.load %di_buf[%n] : memref<100xi64>
    %dj = affine.load %dj_buf[%n] : memref<100xi64>
    %di0 = arith.addi %di, %c-1_i64 : i64
    %c_di = arith.cmpi ult, %di0, %c54_i64 : i64
    llvm.intr.assume %c_di : i1
    %dj0 = arith.addi %dj, %c-1_i64 : i64
    %c_dj = arith.cmpi ult, %dj0, %c22_i64 : i64
    llvm.intr.assume %c_dj : i1
    %dj_off = arith.muli %dj0, %c54_i64 : i64
    %dj_off_idx = arith.index_cast %dj_off : i64 to index
    %di_idx = arith.index_cast %di : i64 to index
    %k_off = affine.apply #map_m1(%k)
    %s0 = arith.addi %k_off, %di_idx : index
    %flat = arith.addi %s0, %dj_off_idx : index
    %i = arith.remui %flat, %c54 : index
    %q0 = arith.divui %flat, %c54 : index
    %j = arith.remui %q0, %c22 : index
    %lev = arith.divui %q0, %c22 : index
    %v = memref.load %src[%lev, %j, %i] : memref<8x22x54xf64>
    affine.store %v, %out[%k, %n] : memref<8x100xf64>
  }
  return
}

// CHECK-LABEL: func.func @halo_fill_assumed
// CHECK: affine.parallel (%[[K:.*]], %[[N:.*]]) = (0, 0) to (8, 100)
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: memref.load %arg0[%[[K]], %{{.*}}, %{{.*}}]

// -----

// Without a dominating assume, k - 1 could wrap 64-bit multiplication by 1188,
// so divui/remui must NOT be simplified away.
func.func @square_level_unassumed_bails(%dst: memref<4x22x54xf64>,
                                        %src: memref<4x22x54xf64>,
                                        %kbuf: memref<1xi64>) {
  %c54 = arith.constant 54 : index
  %c22 = arith.constant 22 : index
  %c-1_i64 = arith.constant -1 : i64
  %c1188_i64 = arith.constant 1188 : i64
  affine.parallel (%arg3) = (0) to (1188) {
    %k = affine.load %kbuf[0] : memref<1xi64>
    %k0 = arith.addi %k, %c-1_i64 : i64
    %koff = arith.muli %k0, %c1188_i64 : i64
    %koff_idx = arith.index_cast %koff : i64 to index
    %flat = arith.addi %arg3, %koff_idx : index
    %i = arith.remui %flat, %c54 : index
    %q0 = arith.divui %flat, %c54 : index
    %j = arith.remui %q0, %c22 : index
    %lev = arith.divui %q0, %c22 : index
    %v = memref.load %src[%lev, %j, %i] : memref<4x22x54xf64>
    memref.store %v, %dst[%lev, %j, %i] : memref<4x22x54xf64>
  }
  return
}

// CHECK-LABEL: func.func @square_level_unassumed_bails
// CHECK: arith.remui
// CHECK: arith.divui

// -----

// An llvm.intr.assume inside a conditional branch does NOT dominate uses after
// the scf.if, so divui/remui after the if must NOT use it.
func.func @non_dominating_assume_bails(%flag: i1, %k: i64) -> (index, index) {
  %c54 = arith.constant 54 : index
  %c4_i64 = arith.constant 4 : i64
  %c1188_i64 = arith.constant 1188 : i64
  scf.if %flag {
    %cond = arith.cmpi ult, %k, %c4_i64 : i64
    llvm.intr.assume %cond : i1
  }
  %koff = arith.muli %k, %c1188_i64 : i64
  %koff_idx = arith.index_cast %koff : i64 to index
  %r = arith.remui %koff_idx, %c54 : index
  %q = arith.divui %koff_idx, %c54 : index
  return %r, %q : index, index
}

// CHECK-LABEL: func.func @non_dominating_assume_bails
// CHECK: arith.remui
// CHECK: arith.divui

// -----

// An affine.for loop containing llvm.intr.assume still parallelizes cleanly.
func.func @affine_for_with_assume_parallelizes(%dst: memref<8xf64>,
                                               %src: memref<8xf64>) {
  %c8_i64 = arith.constant 8 : i64
  affine.for %i = 0 to 8 {
    %ii = arith.index_cast %i : index to i64
    %c = arith.cmpi ult, %ii, %c8_i64 : i64
    llvm.intr.assume %c : i1
    %x = affine.load %src[%i] : memref<8xf64>
    affine.store %x, %dst[%i] : memref<8xf64>
  }
  return
}

// CHECK-LABEL: func.func @affine_for_with_assume_parallelizes
// CHECK: affine.parallel (%{{.*}}) = (0) to (8)

// -----

// Packed index decoded via divsi/remsi with per-dimension assumes
// (GESMExchange shape): assume(ult(remsi(x, 40), 40)) and
// assume(ult(divsi(x, 40), 30)) prove x in [0, 1200), so (x + 1200) / 1200 -> 1.
func.func @packed_divsi_remsi_assumed(%idx: i64) -> (index, index, index) {
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1199_i64 = arith.constant 1199 : i64
  %c-1_i64 = arith.constant -1 : i64
  %c40 = arith.constant 40 : index
  %c30 = arith.constant 30 : index
  %x = arith.addi %idx, %c-1_i64 : i64
  %ri = arith.remsi %x, %c40_i64 : i64
  %qj = arith.divsi %x, %c40_i64 : i64
  %ci = arith.cmpi ult, %ri, %c40_i64 : i64
  llvm.intr.assume %ci : i1
  %cj = arith.cmpi ult, %qj, %c30_i64 : i64
  llvm.intr.assume %cj : i1
  %flat = arith.addi %idx, %c1199_i64 : i64
  %flat_idx = arith.index_cast %flat : i64 to index
  %d2 = arith.remui %flat_idx, %c40 : index
  %q1 = arith.divui %flat_idx, %c40 : index
  %d1 = arith.remui %q1, %c30 : index
  %d0 = arith.divui %q1, %c30 : index
  return %d0, %d1, %d2 : index, index, index
}

// CHECK-LABEL: func.func @packed_divsi_remsi_assumed
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: return %[[C1]], %{{.*}}, %{{.*}} : index, index, index

// -----

// Packed index decoded via LLVM-lowered `srem` (`sub(x, mul(divsi(x, 40), 40))`)
// with per-dimension assumes also proves `x in [0, 1200)`.
func.func @packed_sub_mul_assumed(%idx: i64) -> (index, index, index) {
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1199_i64 = arith.constant 1199 : i64
  %c-1_i64 = arith.constant -1 : i64
  %c40 = arith.constant 40 : index
  %c30 = arith.constant 30 : index
  %x = arith.addi %idx, %c-1_i64 : i64
  %qj = arith.divsi %x, %c40_i64 : i64
  %qmul = arith.muli %qj, %c40_i64 : i64
  %ri = arith.subi %x, %qmul : i64
  %ci = arith.cmpi ult, %ri, %c40_i64 : i64
  llvm.intr.assume %ci : i1
  %cj = arith.cmpi ult, %qj, %c30_i64 : i64
  llvm.intr.assume %cj : i1
  %flat = arith.addi %idx, %c1199_i64 : i64
  %flat_idx = arith.index_cast %flat : i64 to index
  %d2 = arith.remui %flat_idx, %c40 : index
  %q1 = arith.divui %flat_idx, %c40 : index
  %d1 = arith.remui %q1, %c30 : index
  %d0 = arith.divui %q1, %c30 : index
  return %d0, %d1, %d2 : index, index, index
}

// CHECK-LABEL: func.func @packed_sub_mul_assumed
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: return %[[C1]], %{{.*}}, %{{.*}} : index, index, index

// -----

// Negative: one-sided signed assume on `index` (`sge %x, 2147483647`) must NOT
// fabricate a 32-bit upper bound on 64-bit `index`.
func.func @onesided_signed_index_assume_bails(%x: index) -> index {
  %cmax = arith.constant 2147483647 : index
  %c54 = arith.constant 54 : index
  %cond = arith.cmpi sge, %x, %cmax : index
  llvm.intr.assume %cond : i1
  %q = arith.divui %x, %c54 : index
  return %q : index
}

// CHECK-LABEL: func.func @onesided_signed_index_assume_bails
// CHECK: arith.divui %arg0, %c54 : index

// -----

// Negative: `scf.for unsigned` with `assume(sle(%ub, 10))` allows `%ub = -1`
// (unsigned 255), so `%i` is NOT bounded by 10. Use a dynamic step so
// `scf.for unsigned` is not converted to `affine.for`.
func.func @scf_for_unsigned_bails(%ub: i8, %step: i8, %out: memref<1xi8>) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c10 = arith.constant 10 : i8
  %cond = arith.cmpi sle, %ub, %c10 : i8
  llvm.intr.assume %cond : i1
  %scond = arith.cmpi sge, %step, %c1 : i8
  llvm.intr.assume %scond : i1
  scf.for unsigned %i = %c0 to %ub step %step : i8 {
    %q = arith.divui %i, %c10 : i8
    affine.store %q, %out[0] : memref<1xi8>
  }
  return
}

// CHECK-LABEL: func.func @scf_for_unsigned_bails
// CHECK: arith.divui

// -----

// Negative: `divsi(x, 40) ult 30` without a matching non-negative `remsi`
// assume must NOT conclude `x >= 0` (since `divsi(-1, 40) == 0`).
func.func @divsi_without_remsi_bails(%x: i64) -> index {
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1200_i64 = arith.constant 1200 : i64
  %c1200 = arith.constant 1200 : index
  %q = arith.divsi %x, %c40_i64 : i64
  %cj = arith.cmpi ult, %q, %c30_i64 : i64
  llvm.intr.assume %cj : i1
  %flat = arith.addi %x, %c1200_i64 : i64
  %fi = arith.index_cast %flat : i64 to index
  %d0 = arith.divui %fi, %c1200 : index
  return %d0 : index
}

// CHECK-LABEL: func.func @divsi_without_remsi_bails
// CHECK: arith.divui

// -----

// Negative: contradictory assumes must bail cleanly without producing bogus
// folded constants.
func.func @contradictory_assumes_bail(%x: i64) -> i64 {
  %c10 = arith.constant 10 : i64
  %c2 = arith.constant 2 : i64
  %c5 = arith.constant 5 : i64
  %c_lo = arith.cmpi sge, %x, %c10 : i64
  %c_hi = arith.cmpi slt, %x, %c2 : i64
  llvm.intr.assume %c_lo : i1
  llvm.intr.assume %c_hi : i1
  %q = arith.divui %x, %c5 : i64
  return %q : i64
}

// CHECK-LABEL: func.func @contradictory_assumes_bail
// CHECK: arith.divui %arg0, %c5_i64 : i64

// -----

// Non-pessimization: an unrelated assume must not cause `divui`/`remui` on a
// shifted loop IV `[54, 200)` to emit extra `addi`s without eliminating div/rem.
func.func @no_pessimize_shifted_iv(%unrelated: i64, %out_q: memref<200xindex>, %out_r: memref<200xindex>) {
  %c4_i64 = arith.constant 4 : i64
  %c54 = arith.constant 54 : index
  %cond = arith.cmpi ult, %unrelated, %c4_i64 : i64
  llvm.intr.assume %cond : i1
  affine.parallel (%y) = (54) to (200) {
    %q = arith.divui %y, %c54 : index
    %r = arith.remui %y, %c54 : index
    affine.store %q, %out_q[%y] : memref<200xindex>
    affine.store %r, %out_r[%y] : memref<200xindex>
  }
  return
}

// CHECK-LABEL: func.func @no_pessimize_shifted_iv
// CHECK: affine.parallel (%[[Y:.*]]) = (54) to (200)
// CHECK-NEXT: %[[Q:.*]] = arith.divui %[[Y]], %c54 : index
// CHECK-NEXT: %[[R:.*]] = arith.remui %[[Y]], %c54 : index

// -----

// PrepMergeNestedAffineParallelLoops sinks llvm.intr.assume from outer into
// inner affine.parallel so nested parallel loops merge cleanly.
func.func @nested_parallel_with_assume_merges(%dst: memref<4x8xf64>, %src: memref<4x8xf64>, %k: i64) {
  %c4_i64 = arith.constant 4 : i64
  affine.parallel (%i) = (0) to (4) {
    %cond = arith.cmpi ult, %k, %c4_i64 : i64
    llvm.intr.assume %cond : i1
    affine.parallel (%j) = (0) to (8) {
      %v = affine.load %src[%i, %j] : memref<4x8xf64>
      affine.store %v, %dst[%i, %j] : memref<4x8xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func @nested_parallel_with_assume_merges
// CHECK: affine.parallel (%{{.*}}, %{{.*}}) = (0, 0) to (4, 8)
// CHECK-NOT: affine.parallel

// -----

// Byte-scaled signed division (`divsi(index_cast(muli(expr, 8)), 8)`) with
// canceling affine terms folds cleanly under dominating assumes, and constant
// stride shifts (`(idx + 1199) mod/div 40`) normalize to `(idx - 1) mod/div 40`.
func.func @divsi_byte_scale_and_stride_shift(%k_1: i64, %idx: i64) -> (index, index, index) {
  %c-1_i64 = arith.constant -1 : i64
  %c4_i64 = arith.constant 4 : i64
  %c8_i64 = arith.constant 8 : i64
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1188_i64 = arith.constant 1188 : i64
  %c1199_i64 = arith.constant 1199 : i64
  %c8 = arith.constant 8 : index
  %c40 = arith.constant 40 : index
  %c30 = arith.constant 30 : index
  %c16 = arith.constant 16 : index
  %c-16 = arith.constant -16 : index
  %c54 = arith.constant 54 : index

  %k0 = arith.addi %k_1, %c-1_i64 : i64
  %ck = arith.cmpi ult, %k0, %c4_i64 : i64
  llvm.intr.assume %ck : i1

  %p = arith.addi %idx, %c-1_i64 : i64
  %pq = arith.divsi %p, %c40_i64 : i64
  %pm = arith.muli %pq, %c40_i64 : i64
  %pr = arith.subi %p, %pm : i64
  %cpr = arith.cmpi ult, %pr, %c40_i64 : i64
  llvm.intr.assume %cpr : i1
  %cpq = arith.cmpi ult, %pq, %c30_i64 : i64
  llvm.intr.assume %cpq : i1

  // Canceling terms: (+16*a + (-16*a)) = 0, scaled by 8 bytes.
  %res_k = scf.execute_region -> index {
    %r = affine.for %a = 0 to 16 iter_args(%acc = %c8) -> index {
      %a16 = arith.muli %a, %c16 : index
      %am16 = arith.muli %a, %c-16 : index
      %sum_cancel = arith.addi %a16, %am16 : index
      %sum_i64 = arith.index_cast %sum_cancel : index to i64
      %k_mul = arith.muli %k0, %c1188_i64 : i64
      %tot = arith.addi %k_mul, %sum_i64 : i64
      %bytes = arith.muli %tot, %c8_i64 : i64
      %bidx = arith.index_cast %bytes : i64 to index
      %elem = arith.divsi %bidx, %c8 : index
      %elem_div = arith.divui %elem, %c54 : index
      affine.yield %elem_div : index
    }
    scf.yield %r : index
  }

  %s1 = arith.addi %idx, %c1199_i64 : i64
  %s1b = arith.muli %s1, %c8_i64 : i64
  %s1i = arith.index_cast %s1b : i64 to index
  %s1e = arith.divsi %s1i, %c8 : index
  %s1_rem = arith.remui %s1e, %c40 : index
  %s1_div = arith.divui %s1e, %c40 : index
  %s1_j = arith.remui %s1_div, %c30 : index
  %s1_k = arith.divui %s1_div, %c30 : index
  return %res_k, %s1_rem, %s1_k : index, index, index
}

// CHECK-DAG: #[[MAP_MOD40:.+]] = affine_map<()[s0] -> (s0 - ((s0 - 1) floordiv 40) * 40 - 1)>
// CHECK-LABEL: func.func @divsi_byte_scale_and_stride_shift
// CHECK-DAG: %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG: %[[C22:.+]] = arith.constant 22 : index
// CHECK-NOT: arith.divsi %{{.+}}, %c8 : index
// CHECK:     %[[K0:.+]] = arith.addi %arg0, %c-1_i64 : i64
// CHECK:     %[[RESK:.+]] = affine.for
// CHECK:       %[[K0I:.+]] = arith.index_cast %[[K0]] : i64 to index
// CHECK:       %[[KMUL:.+]] = arith.muli %[[K0I]], %[[C22]] overflow<nuw> : index
// CHECK:       affine.yield %[[KMUL]] : index
// CHECK:     }
// CHECK:     %[[IDXI:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:     %[[REM:.+]] = affine.apply #[[MAP_MOD40]]()[%[[IDXI]]]
// CHECK:     return %[[RESK]], %[[REM]], %[[C1]] : index, index, index
