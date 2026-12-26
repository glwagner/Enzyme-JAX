// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(simplify-affine-exprs)" --split-input-file %s | FileCheck %s

// `arith.remsi` on a potentially negative value can be negative (e.g.
// `remsi(-1, 40) == -1`), so neither `remsi %x, 40 < 0` nor
// `ult(remsi %x, 40, 40)` may fold to a constant.
func.func @remsi_unknown_sign_must_not_fold(%in: memref<10xi64>, %out_slt: memref<10xi1>, %out_ult: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %c40 = arith.constant 40 : i64
  affine.parallel (%i) = (0) to (10) {
    %x = affine.load %in[%i] : memref<10xi64>
    %r = arith.remsi %x, %c40 : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %inb = arith.cmpi ult, %r, %c40 : i64
    affine.store %neg, %out_slt[%i] : memref<10xi1>
    affine.store %inb, %out_ult[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @remsi_unknown_sign_must_not_fold
// CHECK:         %[[R:.+]] = arith.remsi %{{.+}}, %c40_i64 : i64
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %[[R]], %c0_i64 : i64
// CHECK:         %[[INB:.+]] = arith.cmpi ult, %[[R]], %c40_i64 : i64
// CHECK:         affine.store %[[NEG]]
// CHECK:         affine.store %[[INB]]

// -----

// `arith.divsi` on a negative dividend truncates toward zero (`divsi(-1, 40)
// == 0`), unlike Euclidean `floordiv(-1, 40) == -1`, so `divsi(-1 - %i, 40) < 0`
// must not fold to `true`.
func.func @divsi_negative_must_not_fold(%out: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %cm1 = arith.constant -1 : i64
  %c40 = arith.constant 40 : i64
  affine.parallel (%i) = (0) to (10) {
    %ii = arith.index_cast %i : index to i64
    %x = arith.subi %cm1, %ii : i64
    %q = arith.divsi %x, %c40 : i64
    %neg = arith.cmpi slt, %q, %c0 : i64
    affine.store %neg, %out[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @divsi_negative_must_not_fold
// CHECK:         %[[Q:.+]] = arith.divsi %{{.+}}, %c40_i64 : i64
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %[[Q]], %c0_i64 : i64
// CHECK:         affine.store %[[NEG]]

// -----

// Positive: when the dividend is provably non-negative on the loop domain,
// `remsi` agrees with Euclidean `mod` and still folds.
func.func @remsi_nonneg_still_folds(%out: memref<10xi1>) {
  %c4 = arith.constant 4 : i64
  affine.parallel (%i) = (0) to (10) {
    %ii = arith.index_cast %i : index to i64
    %r = arith.remsi %ii, %c4 : i64
    %inb = arith.cmpi ult, %r, %c4 : i64
    affine.store %inb, %out[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @remsi_nonneg_still_folds
// CHECK-NOT:     arith.cmpi
// CHECK:         %[[T:.+]] = arith.constant true
// CHECK:         affine.store %[[T]]

// -----

// `divui`, `remui`, and `shrui` on potentially negative (high-bit) signed
// integers must not fold using signed Euclidean semantics, while non-negative
// dividends still fold.
func.func @unsigned_div_rem_shr_sign(%in: memref<10xi64>, %out_keep: memref<10xi1>, %out_fold: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c4 = arith.constant 4 : i64
  %c40 = arith.constant 40 : i64
  affine.parallel (%i) = (0) to (10) {
    %x = affine.load %in[%i] : memref<10xi64>
    %ru = arith.remui %x, %c40 : i64
    %du = arith.divui %x, %c40 : i64
    %su = arith.shrui %x, %c1 : i64
    %c_ru = arith.cmpi slt, %ru, %c0 : i64
    %c_du = arith.cmpi slt, %du, %c0 : i64
    %c_su = arith.cmpi slt, %su, %c0 : i64
    %k0 = arith.ori %c_ru, %c_du : i1
    %k1 = arith.ori %k0, %c_su : i1
    affine.store %k1, %out_keep[%i] : memref<10xi1>

    %ii = arith.index_cast %i : index to i64
    %q = arith.divsi %ii, %c4 : i64
    %f = arith.cmpi slt, %q, %c4 : i64
    affine.store %f, %out_fold[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @unsigned_div_rem_shr_sign
// CHECK:         arith.cmpi slt, %{{.+}}, %c0_i64
// CHECK:         arith.cmpi slt, %{{.+}}, %c0_i64
// CHECK:         arith.cmpi slt, %{{.+}}, %c0_i64
// CHECK:         affine.store %true, %arg2

// -----

// `extui` / `index_castui` on a negative value produces a large positive
// unsigned value and must NOT be modeled as negative signed.
func.func @extui_negative_must_not_fold(%out: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %cm1 = arith.constant -1 : i32
  affine.parallel (%i) = (0) to (10) {
    %ii = arith.index_cast %i : index to i32
    %x = arith.subi %cm1, %ii : i32
    %z = arith.extui %x : i32 to i64
    %neg = arith.cmpi slt, %z, %c0 : i64
    affine.store %neg, %out[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @extui_negative_must_not_fold
// CHECK:         %[[Z:.+]] = arith.extui
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %[[Z]], %c0_i64 : i64
// CHECK:         affine.store %[[NEG]]

// -----

// Lowered Euclidean floordiv `select` wrapping `remsi` on an unknown-sign
// value must not fold to 0.
func.func @lowered_div_wrapping_remsi_must_not_fold(%x: i64, %out: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %cm1 = arith.constant -1 : i64
  %c40 = arith.constant 40 : i64
  %r = arith.remsi %x, %c40 : i64
  affine.parallel (%i) = (0) to (10) {
    %neg = arith.cmpi slt, %r, %c0 : i64
    %inv = arith.subi %cm1, %r : i64
    %num = arith.select %neg, %inv, %r : i64
    %q0 = arith.divsi %num, %c40 : i64
    %qneg = arith.subi %cm1, %q0 : i64
    %q = arith.select %neg, %qneg, %q0 : i64
    %eq = arith.cmpi eq, %q, %c0 : i64
    affine.store %eq, %out[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @lowered_div_wrapping_remsi_must_not_fold
// CHECK:         %[[EQ:.+]] = arith.cmpi eq, %{{.+}}, %c0_i64 : i64
// CHECK:         affine.store %[[EQ]]

// -----

// An `affine.apply` in an enclosing `affine.if` dim position wrapping a
// top-level `remsi` must not bypass the sign check via `dimPos`.
func.func @dimpos_affine_if_remsi_must_not_fold(%x: i64, %out: memref<10xi1>) {
  %c0 = arith.constant 0 : index
  %c40 = arith.constant 40 : i64
  %r = arith.remsi %x, %c40 : i64
  %ri = arith.index_cast %r : i64 to index
  affine.parallel (%i) = (0) to (10) {
    %d = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%i)[%ri]
    affine.if affine_set<(d0) : (d0 + 100 >= 0)>(%d) {
      %neg = arith.cmpi slt, %d, %c0 : index
      affine.store %neg, %out[%i] : memref<10xi1>
    }
  }
  return
}

// CHECK-LABEL: func.func @dimpos_affine_if_remsi_must_not_fold
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %{{.+}}, %c0 : index
// CHECK:         affine.store %[[NEG]]
