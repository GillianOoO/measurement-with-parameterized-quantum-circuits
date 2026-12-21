"""Verify the polynomial boundary, certified scales and public SRDD interfaces."""
import csv
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from molecular.large.algebra import certified
from molecular.large.fit import benchmark_case
from mpqc_measurement import run_srdd, SRDDConfig, load_integrals


class CertifiedTests(unittest.TestCase):
    def test_diagonal_bound(self):
        # Three spatial orbitals only. Explicit eigenvalues are a test oracle.
        rng = np.random.default_rng(630)
        z = rng.normal(size=(7, 3, 3))
        z = (z + z.transpose(0,2,1))/2
        x = rng.normal(size=(7, 3))
        occupations = np.array(list(itertools.product(range(3), repeat=3)))
        vals = np.array([.5 * np.einsum("i,kij,j->k", n,z,n)
                         + (x-.5*np.diagonal(z,axis1=1,axis2=2)) @ n for n in occupations])
        self.assertTrue(np.all(certified(z,x) >= .5*np.ptp(vals,axis=0)-1.e-12))

    def test_integral_only(self):
        for name in ("N2", "BeH2"):
            case = benchmark_case(name)
            data = load_integrals(case.integral_file, case.electrons)
            np.testing.assert_allclose(data.two_body_chemist,case.read()[2],atol=1.e-11)
            self.assertFalse(hasattr(data,"matrix"))

    def test_h4_no_state_access(self):
        base = np.load
        seen = []
        def checked(p,*args,**kwargs):
            seen.append(str(p))
            if 'states.npz' in str(p):
                raise AssertionError("Benchmark state accessed during preprocessing")
            return base(p,*args,**kwargs)
        with tempfile.TemporaryDirectory() as root, patch.object(np,'load',checked):
            result=run_srdd("H4",3000,output=root)
            self.assertTrue(result.design.exists())
            self.assertTrue(seen)
            self.assertEqual((result.rank, result.depth, sum(result.allocation)), (5,2,3000))
            self.assertEqual(sum(v>0 for v in result.allocation),6)

    def test_custom_integral_path(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'test.npz'
            g=np.zeros((2,)*4)
            g[0,0,0,0],g[1,1,1,1]=.65,.52
            g[0,0,1,1]=g[1,1,0,0]=.18
            np.savez(path,one_body=[[-1.,.08],[.08,.45]],two_body_chemist=g,
                     n_electrons=2, constant=.1, state=np.array([np.nan]))
            result=run_srdd(path,200,config=SRDDConfig((1,2)),output=Path(root)/'custom')
            self.assertTrue(result.design.exists())
            self.assertEqual(sum(result.allocation),200)
            self.assertTrue(np.isfinite(result.loss))

    def test_molecular_resources(self):
        root=Path(__file__).resolve().parents[1]/'molecular'
        with (root/'small/results/resources.csv').open(encoding='utf8') as f:
            rows=list(csv.DictReader(f))
        values={r['molecule']:(int(r['Kset']),int(r['required_measurements'])) for r in rows}
        for m in ('BeH2','N2'):
            with (root/'large/reference'/m/'curve.csv').open(encoding='utf8') as f:
                r,=[q for q in csv.DictReader(f) if q['T']=='3000']
            self.assertEqual(r['mode'],'certified')
            values[m]=(int(r['K_set']),int(r['required_001']))
        self.assertEqual(values,{'H4':(6,5633),'H6':(4,219),'BeH2':(21,9660),'N2':(56,34790)})
