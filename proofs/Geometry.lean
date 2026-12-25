import Std

namespace EntropyGeometry

def dyadic (bits : Nat) (n : Int) : Rat :=
  (n : Rat) / (2 ^ bits : Nat)

theorem dyadic_add (bits : Nat) (n m : Int) :
    dyadic bits n + dyadic bits m = dyadic bits (n + m) := by
  simp only [dyadic, Rat.div_def, Rat.intCast_add, Rat.add_mul]

theorem dyadic_congruence_trans (q : Nat) (n m t a b : Int)
    (h1 : n - m = (2 ^ q : Nat) * a)
    (h2 : m - t = (2 ^ q : Nat) * b) :
    n - t = (2 ^ q : Nat) * (a + b) := by
  calc
    n - t = (n - m) + (m - t) := by omega
    _ = (2 ^ q : Nat) * a + (2 ^ q : Nat) * b := by rw [h1, h2]
    _ = (2 ^ q : Nat) * (a + b) := by exact (Int.mul_add _ _ _).symm

theorem wire_triangle (a b c : Int) :
    2 * (a + b + c) = (a + b) + (b + c) + (c + a) := by
  omega

theorem wire_triangle_lower_bound (a b c m : Int)
    (hab : m ≤ a + b) (hbc : m ≤ b + c) (hca : m ≤ c + a) :
    3 * m ≤ 2 * (a + b + c) := by
  omega

structure Vec3 where
  x : Int
  y : Int
  z : Int

def Vec3.coord (v : Vec3) (i : Fin 3) : Int :=
  if i.val = 0 then v.x else if i.val = 1 then v.y else v.z

def outer (v : Vec3) (i j : Fin 3) : Int :=
  v.coord i * v.coord j

def dot (v w : Vec3) : Int :=
  v.x * w.x + v.y * w.y + v.z * w.z

theorem outer_symmetric (v : Vec3) (i j : Fin 3) :
    outer v i j = outer v j i := by
  exact Int.mul_comm _ _

theorem outer_trace (v : Vec3) :
    outer v 0 0 + outer v 1 1 + outer v 2 2 = dot v v := by
  rfl

theorem outer_diagonal_nonnegative (v : Vec3) (i : Fin 3) :
    0 ≤ outer v i i := by
  by_cases h : 0 ≤ v.coord i
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

theorem mobility_positive (a b t : Int) (ha : 0 ≤ a) (hab : a ≤ b) (ht : 0 ≤ t) :
    0 ≤ b * (1 + t) - a * t := by
  have h : b * (1 + t) - a * t = b + (b - a) * t := by
    simp only [Int.mul_add, Int.mul_one, Int.sub_mul]
    omega
  rw [h]
  exact Int.add_nonneg (by omega) (Int.mul_nonneg (by omega) ht)

theorem scalar_tensor_trace_match (a b t : Int) :
    3 * (b * (1 + t) - a * t) = 3 * b * (1 + t) - a * (3 * t) := by
  rw [Int.mul_sub, Int.mul_assoc 3 b, Int.mul_left_comm a 3 t]

end EntropyGeometry
