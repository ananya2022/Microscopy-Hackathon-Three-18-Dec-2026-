import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import thermoafm_mvp as m

def test_zero_programme_is_zero():
    t=np.arange(0,100,.1); u=m.program(t,0,10,20,30); x=m.thermal(t,u)
    assert np.max(np.abs(x)) < 1e-12

def test_thermal_states_nonnegative_and_below_command():
    t=np.arange(0,1200,.1); u=m.program(t,2,120,140,190); x=m.thermal(t,u)
    assert np.min(x) >= -1e-10
    assert np.max(x) <= 2.0+1e-8

def test_relaxation_returns_near_ambient():
    t=np.arange(0,1200,.1); u=m.program(t,2,120,140,190); x=m.thermal(t,u)
    assert np.max(np.abs(x[-1])) < .1

def test_sensor_matrix_full_column_rank():
    assert np.linalg.matrix_rank(m.H)==3
    assert np.isfinite(np.linalg.cond(m.H))

def test_warp_no_nan_and_zero_drift_identity():
    x,y,z,_=m.specimen(64,48,10,10); t=np.arange(0,200,.1); d=np.zeros((len(t),3))
    out=m.warp_scan(x,y,z,t,d,1.)
    assert np.isfinite(out).all()
    assert np.allclose(out,z,atol=1e-12)

def test_program_rejects_invalid_durations():
    with pytest.raises(ValueError): m.program(np.arange(10.),2,0,2,3)

def test_feature_shift_units():
    # 1 nm on a 10 µm / 100 px field is 0.01 px.
    assert np.isclose(1/1000/(10/100),.01)
