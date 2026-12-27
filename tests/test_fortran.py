import unittest
from types import SimpleNamespace
from unittest import mock

from bench_localllm import checker_unavailable, fortran_fem_check, fortran_quadrature_check
from tools import FORTRAN


VALID_FEM = """
module fem1d_mod
  implicit none
contains
  subroutine solve_poisson_1d(n_elem, l2_error, max_error)
    implicit none
    integer, intent(in) :: n_elem
    real(kind=8), intent(out) :: l2_error, max_error
    real(kind=8), allocatable :: lower(:), diagonal(:), upper(:), rhs(:)
    real(kind=8), allocatable :: cp(:), dp(:), u(:)
    real(kind=8) :: gp2(2), gp5(5), w5(5), h, xmid, x, xi
    real(kind=8) :: n1, n2, fval, uh, exact, err, err2
    integer :: nint, e, j, i

    if (n_elem < 1) then
      l2_error = huge(1.0d0)
      max_error = huge(1.0d0)
      return
    end if

    h = 1.0d0 / dble(n_elem)
    nint = n_elem - 1
    allocate(u(0:n_elem))
    u = 0.0d0

    if (nint > 0) then
      allocate(lower(nint), diagonal(nint), upper(nint), rhs(nint), cp(nint), dp(nint))
      lower = -1.0d0 / h
      diagonal = 2.0d0 / h
      upper = -1.0d0 / h
      rhs = 0.0d0
      gp2(1) = -1.0d0 / sqrt(3.0d0)
      gp2(2) = 1.0d0 / sqrt(3.0d0)

      do e = 1, n_elem
        xmid = (dble(e) - 0.5d0) * h
        do j = 1, 2
          xi = gp2(j)
          x = xmid + 0.5d0 * h * xi
          n1 = 0.5d0 * (1.0d0 - xi)
          n2 = 0.5d0 * (1.0d0 + xi)
          fval = exp(x) * (3.0d0 * x + x * x)
          if (e > 1) rhs(e - 1) = rhs(e - 1) + 0.5d0 * h * n1 * fval
          if (e < n_elem) rhs(e) = rhs(e) + 0.5d0 * h * n2 * fval
        end do
      end do

      cp(1) = upper(1) / diagonal(1)
      dp(1) = rhs(1) / diagonal(1)
      do i = 2, nint
        cp(i) = upper(i) / (diagonal(i) - lower(i) * cp(i - 1))
        dp(i) = (rhs(i) - lower(i) * dp(i - 1)) / &
                (diagonal(i) - lower(i) * cp(i - 1))
      end do
      u(nint) = dp(nint)
      do i = nint - 1, 1, -1
        u(i) = dp(i) - cp(i) * u(i + 1)
      end do
      deallocate(lower, diagonal, upper, rhs, cp, dp)
    end if

    gp5 = (/ -0.906179845938664d0, -0.538469310105683d0, 0.0d0, &
              0.538469310105683d0,  0.906179845938664d0 /)
    w5 = (/ 0.236926885056189d0, 0.478628670499366d0, 0.568888888888889d0, &
            0.478628670499366d0, 0.236926885056189d0 /)
    err2 = 0.0d0
    max_error = 0.0d0
    do e = 1, n_elem
      xmid = (dble(e) - 0.5d0) * h
      do j = 1, 5
        xi = gp5(j)
        x = xmid + 0.5d0 * h * xi
        n1 = 0.5d0 * (1.0d0 - xi)
        n2 = 0.5d0 * (1.0d0 + xi)
        uh = n1 * u(e - 1) + n2 * u(e)
        exact = x * (1.0d0 - x) * exp(x)
        err = uh - exact
        err2 = err2 + 0.5d0 * h * w5(j) * err * err
        max_error = max(max_error, abs(err))
      end do
    end do
    l2_error = sqrt(err2)
    deallocate(u)
  end subroutine solve_poisson_1d
end module fem1d_mod
"""

VALID_QUADRATURE = """
module quad1d_mod
  implicit none
contains
  subroutine integrate_x4(n, integral)
    implicit none
    integer, intent(in) :: n
    real(kind=8), intent(out) :: integral
    real(kind=8) :: h, x, total
    integer :: i
    if (n < 2 .or. mod(n, 2) /= 0) then
      integral = -1.0d0
      return
    end if
    h = 1.0d0 / dble(n)
    total = 0.0d0
    do i = 1, n - 1
      x = dble(i) * h
      if (mod(i, 2) == 0) then
        total = total + 2.0d0 * x**4
      else
        total = total + 4.0d0 * x**4
      end if
    end do
    integral = (h / 3.0d0) * (1.0d0 + total)
  end subroutine integrate_x4
end module quad1d_mod
"""


@unittest.skipUnless(FORTRAN, "gfortran or a working sandbox missing")
class Fortran90BenchmarkTests(unittest.TestCase):
    def test_fem_solver_compiles_runs_and_matches_reference(self):
        score, detail = fortran_fem_check(VALID_FEM)
        self.assertEqual(score, 1.0, detail)
        self.assertIn("L2 and max errors right", detail)

    def test_fem_with_another_load_quadrature_is_wrong(self):
        # Right-hand side at the midpoint instead of the 2-point Gauss rule: the L2 error is 10% too low.
        midpoint = VALID_FEM.replace("do j = 1, 2\n          xi = gp2(j)", "do j = 1, 1\n          xi = 0.0d0").replace(
            "0.5d0 * h * n1 * fval", "h * n1 * fval").replace("0.5d0 * h * n2 * fval", "h * n2 * fval")
        self.assertNotEqual(midpoint, VALID_FEM)
        score, detail = fortran_fem_check(midpoint)
        self.assertEqual(score, 0.0, detail)
        self.assertIn("L2 error with 16 elements", detail)

    def test_simpson_solver_compiles_and_matches_simpson(self):
        score, detail = fortran_quadrature_check(VALID_QUADRATURE)
        self.assertEqual(score, 1.0, detail)
        self.assertIn("composite Simpson right for n = 10, 20 and 40", detail)

    def test_hardcoded_value_or_trapezoids_are_wrong(self):
        # A hard-coded 0.2 or the trapezoidal rule must not earn anything.
        hardcoded = VALID_QUADRATURE.replace("integral = (h / 3.0d0) * (1.0d0 + total)", "integral = 0.2d0")
        trapezoids = VALID_QUADRATURE.replace("2.0d0 * x**4", "x**4").replace("4.0d0 * x**4", "x**4").replace(
            "integral = (h / 3.0d0) * (1.0d0 + total)", "integral = h * (0.5d0 + total)")
        for code in (hardcoded, trapezoids):
            self.assertNotEqual(code, VALID_QUADRATURE)
            score, detail = fortran_quadrature_check(code)
            self.assertEqual(score, 0.0, detail)
            self.assertIn("composite Simpson gives", detail)

    def test_a_compiler_without_its_linker_gives_no_mark(self):
        # Fedora: /usr/bin/ld is a link to /etc/alternatives, once absent from the sandbox. A right answer got 0.
        for message in ("collect2: fatal error: cannot find 'ld'\ncompilation terminated.",
                        "/usr/bin/ld: cannot find -lgfortran: No such file or directory\ncollect2: error: ld returned 1",
                        "gfortran: fatal error: cannot execute 'as': execvp: No such file or directory"):
            failed = mock.patch("bench_localllm.run_limited", return_value=SimpleNamespace(returncode=1, stdout="", stderr=message))
            for check, code in ((fortran_fem_check, VALID_FEM), (fortran_quadrature_check, VALID_QUADRATURE)):
                with failed:
                    self.assertTrue(checker_unavailable(check(code)[1]), message)
        quoted = "candidate.f90:7:5:\n\n    7 | x = 'ld: cannot find -lx'\n      |     1\nError: Unclassifiable statement"
        with mock.patch("bench_localllm.run_limited", return_value=SimpleNamespace(returncode=1, stdout="", stderr=quoted)):
            self.assertFalse(checker_unavailable(fortran_fem_check(VALID_FEM)[1]))

    def test_a_refused_program_shows_its_first_error(self):
        # The driver then misses the module: the last line, "compilation terminated.", explained nothing.
        for check, code, right, wrong in ((fortran_fem_check, VALID_FEM, "xi = gp2(j)", "xi = gp3(j)"),
                                          (fortran_quadrature_check, VALID_QUADRATURE, "x = dble(i) * h", "y = dble(i) * h")):
            self.assertIn(right, code)
            score, detail = check(code.replace(right, wrong))
            self.assertEqual(score, 0.0)
            self.assertRegex(detail, r"^Fortran compilation refused \(.*(?:gp3|y).* has no IMPLICIT type")

    def test_missing_fortran_module_is_rejected(self):
        score, detail = fortran_fem_check("print('not Fortran')")
        self.assertEqual(score, 0.0)
        self.assertIn("module fem1d_mod not found", detail)

    def test_fortran95_only_forall_extension_is_rejected(self):
        extended = VALID_QUADRATURE.replace(
            "    do i = 1, n - 1",
            "    forall (i = 1:n-1) total = total + 1.0d0"
        )
        score, detail = fortran_quadrature_check(extended)
        self.assertEqual(score, 0.0)
        self.assertIn("FORALL is later than Fortran 90", detail)


if __name__ == "__main__":
    unittest.main()
