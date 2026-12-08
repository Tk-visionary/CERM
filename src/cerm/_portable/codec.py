"""Versioned JSON + typed little-endian arrays, never pickle.

The digest detects accidental corruption; it is not authentication.
Bound input size and decoded array size. No filenames, imports, class
names, object dtypes or executable expressions are resolved from a file.
"""
import base64
import binascii
import hashlib
import hmac
import json
import math
from pathlib import Path
import tempfile

import numpy as np


FORMAT = "cerm.structured.portable"
VERSION = 1
MAX_BYTES = 512 * 1024 * 1024
DTYPES = {"f8": np.dtype("<f8"), "i8": np.dtype("<i8"), "b1": np.dtype("?")}


def pack(x):
    if isinstance(x,np.ndarray):
        if x.dtype.kind in "USO":
            values=x.tolist()
            if x.ndim!=1 or any(type(v) not in (str,bool,int,float) for v in values):
                raise ValueError("Portable labels require primitive scalar values")
            return {"$labels":pack(values)}
        kind = {"f":"f8","i":"i8","u":"i8","b":"b1"}.get(x.dtype.kind)
        if kind is None:
            raise ValueError("Unsupported portable array dtype")
        if x.dtype.kind=="u" and x.size and x.max()>np.iinfo(np.int64).max:
            raise ValueError("Unsigned array outside portable int64 range")
        a = np.ascontiguousarray(x,dtype=DTYPES[kind])
        if kind=="f8" and not np.isfinite(a).all():
            raise ValueError("Nonfinite portable array")
        return {"$array":kind,"shape":list(a.shape),
                "data":base64.b64encode(a.tobytes()).decode("ascii")}
    if isinstance(x,np.generic):
        return pack(x.item())
    if x is None or isinstance(x,(str,bool,int)):
        return x
    if isinstance(x,float):
        if not math.isfinite(x):
            raise ValueError("Nonfinite portable scalar")
        return x
    if isinstance(x,(tuple,list)):
        return [pack(t) for t in x]
    if isinstance(x,dict) and all(isinstance(k,str) and not k.startswith("$") for k in x):
        return {k:pack(v) for k,v in x.items()}
    raise ValueError(f"Unsupported portable data type: {type(x).__name__}")


def unpack(x,depth=0):
    if depth>64:
        raise ValueError("Portable state nesting limit exceeded")
    def child(v):
        return unpack(v,depth+1)
    if isinstance(x,list):
        return tuple(child(v) for v in x)
    if not isinstance(x,dict):
        if x is not None and not isinstance(x,(str,int,float,bool)):
            raise ValueError("Invalid portable scalar")
        if isinstance(x,float) and not math.isfinite(x):
            raise ValueError("Nonfinite portable scalar")
        return x
    if "$array" in x:
        if set(x)!={"$array","shape","data"} or x["$array"] not in DTYPES:
            raise ValueError("Invalid portable array")
        dt=DTYPES[x["$array"]]
        shape=x["shape"]
        if (not isinstance(shape,list) or len(shape)>4 or
                any(type(v) is not int or v<0 or v>MAX_BYTES for v in shape)):
            raise ValueError("Invalid portable array shape")
        size=math.prod(shape)*dt.itemsize
        if size>MAX_BYTES or not isinstance(x["data"],str) or len(x["data"])!=4*((size+2)//3):
            raise ValueError("Invalid portable array size")
        raw=base64.b64decode(x["data"],validate=True)
        if len(raw)!=size:
            raise ValueError("Invalid portable array payload")
        a=np.frombuffer(raw,dtype=dt).reshape(shape)
        if dt.kind=="f" and not np.isfinite(a).all():
            raise ValueError("Nonfinite portable array")
        return a
    if "$labels" in x:
        if set(x)!={"$labels"} or not isinstance(x["$labels"],list):
            raise ValueError("Invalid portable labels")
        labels=child(x["$labels"])
        if any(not isinstance(v,(str,bool,int,float)) for v in labels):
            raise ValueError("Portable labels must be primitive scalars")
        return np.asarray(labels)
    if any(k.startswith("$") for k in x):
        raise ValueError("Unknown portable data tag")
    return {k:child(v) for k,v in x.items()}


def canonical(x):
    return json.dumps(x,ensure_ascii=True,allow_nan=False,sort_keys=True,
                      separators=(",",":")).encode("utf-8")


def write_state(path,state):
    payload=pack(state)
    digest=hashlib.sha256(canonical(payload)).hexdigest()
    data=canonical({"format":FORMAT,"version":VERSION,"sha256":digest,"state":payload})
    if len(data)>MAX_BYTES:
        raise ValueError("Portable model exceeds format v1 size limit")
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=p.parent,prefix="."+p.name+".",delete=False) as f:
            tmp=Path(f.name)
            f.write(data)
        tmp.replace(p)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return p


def no_duplicates(pairs):
    d={}
    for k,v in pairs:
        if k in d:
            raise ValueError("Duplicate portable JSON key")
        d[k]=v
    return d


def read_state(path):
    try:
        with Path(path).open("rb") as f:
            data=f.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:
            raise ValueError("Portable model exceeds format v1 size limit")
        envelope=json.loads(data,object_pairs_hook=no_duplicates)
        if (not isinstance(envelope,dict) or set(envelope)!={"format","version","sha256","state"}
                or envelope["format"]!=FORMAT or type(envelope["version"]) is not int
                or envelope["version"]!=VERSION):
            raise ValueError("Unsupported portable model format or version")
        digest=hashlib.sha256(canonical(envelope["state"])).hexdigest()
        if not isinstance(envelope["sha256"],str) or not hmac.compare_digest(digest,envelope["sha256"]):
            raise ValueError("Portable model checksum mismatch")
        return unpack(envelope["state"])
    except (ValueError,TypeError,KeyError,OverflowError,RecursionError,binascii.Error) as exc:
        raise ValueError(f"Invalid portable model: {exc}") from exc
