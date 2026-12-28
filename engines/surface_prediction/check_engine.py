def check():
    import numpy as np
    from scipy import ndimage as nd
    from socratic_method.atlas.engine import encode,decode,repair,recover

    a=np.zeros((17,54,80),"f")
    a[:,16:19,5:75]=a[:,30:33,5:75]=.9
    s=a.copy()
    a[:,19:30,39:41]=.9
    base,atlas=decode(encode(s,a))
    src,cuts,_=recover(base,atlas,review="persistent")
    m,_,_,_=repair(src,cuts,s>=.35,a>=.5,np.full(a.shape,90,"u1"))
    if nd.label(m,np.ones((3,)*3))[1]!=2 or not (m[8,17,15] and m[8,31,68]):
        raise RuntimeError("bridge test failed")
    keep=s>.35
    gap=np.zeros_like(keep)
    gap[8,16:19,20:30]=True
    m,add,_,_=repair((keep&~gap).astype("u1"),gap,keep,keep,np.full(a.shape,90,"u1"))
    if not np.array_equal(m,keep) or not np.array_equal(add,gap):
        raise RuntimeError("supported repair test failed")
    print("Socratic Atlas selftest passed")
