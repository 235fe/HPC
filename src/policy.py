"""Proposal and eligibility rules for the manuscript. See REPRODUCIBILITY.md for arm IDs."""
import hashlib

def uniform(job, i):
    msg=f"official-router-control-v1|{job['physical_initial_state_hash']}|{job['policy_seed']}|{i}"
    return int.from_bytes(hashlib.sha256(msg.encode()).digest()[:8],'big')/2**64

def gate(arm, i, score, previous, last, count, job, params, policy_state=None):
    eligible=count<4 and (last is None or i-last>=4)
    if arm=='F': return False
    if arm=='H': return bool(eligible and (i in (3,10,17) or score>.1))
    if arm=='S': return bool(eligible and score>.1)
    if arm=='T': return bool(eligible and i in (3,10,17))
    if arm=='R':
        probability=params.get('random_probability_by_suite',{}).get(job['suite'],params['random_probability'])
        return bool(eligible and uniform(job,i)<probability)
    if arm=='P':
        limit=700 if job['suite']=='libero_10' else 400
        phases=params.get('periodic_phases_by_suite',{}).get(job['suite'],params['periodic_phases'])
        return bool(eligible and (i*10/limit)>=phases[count])
    if arm=='AR':
        limit=700 if job['suite']=='libero_10' else 400
        b=min(3,int((i*10/limit)*4))
        msg=f"hpr-ar-v1|{job['physical_initial_state_hash']}|{job['policy_seed']}|{i}"
        u=int.from_bytes(hashlib.sha256(msg.encode()).digest()[:8],'big')/2**64
        return bool(eligible and (i in (3,10,17) or u<params['ar_probability_by_suite'][job['suite']][b]))
    if arm=='ALWAYS': return True
    raise ValueError(arm)
