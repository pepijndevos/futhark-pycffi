import unittest

import numpy as np
from numpy.testing import assert_array_equal

# isort: off
import _test
import _test_badconsts
# isort: on

from futhark_ffi import Futhark
from futhark_ffi.compat import FutharkCompat


class TestFFI(unittest.TestCase):
    def setUp(self):
        self.fut = Futhark(_test)

    def test_int(self):
        self.assertEqual(self.fut.test1(5), 6)

    def test_list_input(self):
        data = np.arange(10)
        self.assertEqual(self.fut.test2(data), np.sum(data))

    def test_list_output(self):
        data = np.arange(10)
        res = self.fut.test3(data)
        pyres = self.fut.from_futhark(res)
        assert_array_equal(pyres, np.cumsum(data))

    def test_multi_output(self):
        self.assertEqual(self.fut.test4(4,5), (4+5, 4-5))

    def test_2d(self):
        data = np.arange(9).reshape(3,3)

        res = self.fut.test5(data)
        pyres = self.fut.from_futhark(res)
        assert_array_equal(pyres, data*2)

        res = self.fut.test5(data.T)
        pyres = self.fut.from_futhark(res)
        assert_array_equal(pyres, (data*2).T)

    def test_opaque(self):
        res = self.fut.test6(10)
        (pos, neg) = self.fut.test7(res)
        (pos, neg) = self.fut.from_futhark(pos, neg)
        assert_array_equal(pos, np.arange(10))
        assert_array_equal(neg, -np.arange(10))

    def test_store(self):
        stored = self.fut.test10a(42)
        intermediate = self.fut.store_testOpaque(stored)
        restored = self.fut.restore_testOpaque(intermediate)
        self.assertEqual(self.fut.test10b(stored), self.fut.test10b(restored))
        with self.assertRaises(ValueError):
            self.fut.restore_testOpaque(np.arange(0))

    def test_bool(self):
        res = self.fut.test8(True)
        self.assertEqual(res, False)

    def test_error(self):
        with self.assertRaises(ValueError):
            self.fut.test9(np.arange(4))

    def test_tuple_input(self):
        self.assertEqual(self.fut.test11((1.5, 2)), 3.5)
        self.assertEqual(self.fut.test11([1.5, 2]), 3.5)

    def test_tuple_input_array(self):
        self.assertEqual(self.fut.test12((np.arange(5), 10)), 20)
        # An element may also be a value returned by an entry point.
        self.assertEqual(self.fut.test12((self.fut.test3(np.arange(4)), 0)), 10)

    def test_tuple_input_nested(self):
        self.assertEqual(self.fut.test13(((1, 2), True)), 1)
        self.assertEqual(self.fut.test13(((1, 2), False)), 2)

    def test_tuple_input_wrong_length(self):
        with self.assertRaises(ValueError):
            self.fut.test11((1.5,))
        with self.assertRaises(ValueError):
            self.fut.test13(((1, 2, 3), True))

    def test_issue25(self):
        with self.assertRaises(ValueError):
            self.fut.from_futhark(self.fut.issue25(np.arange(10,dtype=np.int32)))

    def test_scalar_result_error(self):
        with self.assertRaises(ValueError):
            self.fut.issue25_scalar(np.arange(10,dtype=np.int32))

class TestCompat(unittest.TestCase):
    def setUp(self):
        self.fut = FutharkCompat(_test)

    def test_int(self):
        self.assertEqual(self.fut.test1(5), 6)

    def test_list_input(self):
        data = np.arange(10)
        self.assertEqual(self.fut.test2(data), np.sum(data))

    def test_list_output(self):
        data = np.arange(10)
        res = self.fut.test3(data).get()
        assert_array_equal(res, np.cumsum(data))

    def test_multi_output(self):
        self.assertEqual(self.fut.test4(4,5), (4+5, 4-5))

    def test_2d(self):
        data = np.arange(9).reshape(3,3)

        res = self.fut.test5(data).get()
        assert_array_equal(res, data*2)

        res = self.fut.test5(data.T).get()
        assert_array_equal(res, (data*2).T)

    def test_opaque(self):
        res = self.fut.test6(10)
        (pos, neg) = self.fut.test7(res)
        assert_array_equal(pos.get(), np.arange(10))
        assert_array_equal(neg.get(), -np.arange(10))

    def test_bool(self):
        res = self.fut.test8(True)
        self.assertEqual(res, False)

    def test_error(self):
        with self.assertRaises(ValueError):
            self.fut.test9(np.arange(4))

    def test_tuple_input(self):
        self.assertEqual(self.fut.test11((1.5, 2)), 3.5)

    def test_tuple_input_gettable(self):
        arr = self.fut.test3(np.arange(4))
        self.assertEqual(self.fut.test12((arr, 0)), 10)

    def test_bad_consts(self):
        self.assertRaises(Exception, Futhark, _test_badconsts)

if __name__ == '__main__':
    unittest.main()
