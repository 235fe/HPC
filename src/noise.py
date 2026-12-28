"""Deterministic camera noise independent of global/model/random-gate RNGs."""
import hashlib, json
import numpy as np

CAMERAS=('agentview_image','robot0_eye_in_hand_image')
SIGMA=12.75

def digest(a):
    a=np.asarray(a)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+np.ascontiguousarray(a).tobytes()).hexdigest()

def nonimage(obs):
    return {k:digest(v) for k,v in obs.items() if k not in CAMERAS}

def perturb(obs,job,environment_step):
    sigma=0. if job.get('noise_condition')=='CLEAN' else SIGMA
    before=nonimage(obs);source={k:digest(obs[k]) for k in CAMERAS}
    result=dict(obs);field_hash={};output_hash={}
    for camera in CAMERAS:
        raw=np.asarray(obs[camera]);assert raw.dtype==np.uint8 and raw.ndim==3 and raw.shape[-1]==3
        key='|'.join(map(str,('noise-routing-v1',job['suite'],job['task'],job['physical_initial_state_hash'],job['policy_seed'],environment_step,camera)))
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest(),'big'))
        field=rng.normal(0.,sigma,size=raw.shape)
        result[camera]=np.clip(np.rint(raw.astype(np.float64)+field),0,255).astype(np.uint8)
        field_hash[camera]=digest(field);output_hash[camera]=digest(result[camera])
    assert nonimage(result)==before and nonimage(obs)==before
    assert source=={k:digest(obs[k]) for k in CAMERAS}
    return result,dict(version='noise-routing-v1',sigma_rgb=sigma,environment_step=int(environment_step),
        raw_image_sha256=source,perturbed_image_sha256=output_hash,noise_field_sha256=field_hash,
        rng_excludes_arm=True,nonimage_unchanged=True,source_images_unchanged=True)

def selftest():
    import random
    obs={CAMERAS[0]:np.full((32,32,3),127,np.uint8),CAMERAS[1]:np.full((32,32,3),127,np.uint8),
         'robot0_joint_pos':np.arange(7,dtype=np.float64),'robot0_gripper_qpos':np.zeros(2)}
    job=dict(suite='libero_spatial',task=0,physical_initial_state_hash='fixture',policy_seed=15485863)
    np_before=np.random.get_state();py_before=random.getstate()
    a,ma=perturb(obs,job,30);b,mb=perturb(obs,{**job,'arm':'P'},30)
    assert all(np.array_equal(a[k],b[k]) for k in CAMERAS) and ma==mb
    assert random.getstate()==py_before
    np_after=np.random.get_state();assert np_before[0]==np_after[0] and np.array_equal(np_before[1],np_after[1]) and np_before[2:]==np_after[2:]
    _,seed=perturb(obs,{**job,'policy_seed':32452843},30);_,step=perturb(obs,job,31)
    assert seed['noise_field_sha256']!=ma['noise_field_sha256'] and step['noise_field_sha256']!=ma['noise_field_sha256']
    assert ma['noise_field_sha256'][CAMERAS[0]]!=ma['noise_field_sha256'][CAMERAS[1]]
    assert all(np.any(a[k]!=obs[k]) and a[k].dtype==np.uint8 and a[k] is not obs[k] for k in CAMERAS)
    return dict(status='PASS',deterministic=True,arm_independent=True,global_rng_unchanged=True,
        seed_and_step_and_camera_separation=True,no_inplace_mutation=True,nonimage_unchanged=True)
