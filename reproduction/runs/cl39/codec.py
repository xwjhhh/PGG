from packet import *
def pack(x,bits):
    if bits==3:return encode(x)
    if bits==16:return x.bfloat16()
    z=torch.nn.functional.pad(x.flatten(),(0,-x.numel()%64)).view(-1,64)
    lim=2**(bits-1)-1
    u=(z.abs().amax(1,keepdim=True)/lim).clamp_min(1.e-8)
    for _ in range(3):
        a=(z/u).round().clamp(-lim,lim)
        u=((a*z).sum(1,True)/a.square().sum(1,True).clamp_min(1.)).clamp_min(1.e-8)
    q=((z/u).round().clamp(-lim,lim)+lim).byte().numpy()
    b=np.packbits((q[:,:,None]>>np.arange(bits,dtype=np.uint8))&1).copy()
    return torch.from_numpy(b),u.half()
def decode_sym(new,delta,bits):
    ans={}
    for k,q in delta.items():
        if not isinstance(q,dict):
            ans[k]=q
            continue
        n=new[k].shape[0]//2
        if bits==16:
            half=q['packed'].float()
        else:
            b,u=q['packed']
            v=np.unpackbits(b.numpy()).reshape(-1,bits)@(1<<np.arange(bits,dtype=np.uint8))
            r=((torch.from_numpy(v).view(-1,64).float()-(2**(bits-1)-1))*u.float()).flatten()
            half=new[k][:n]+r[:new[k][:n].numel()].reshape_as(new[k][:n])
        ans[k]=torch.cat([half,half[:,q['i']]*q['si']*q['sj'][:,None]],0)
        assert torch.isfinite(ans[k]).all()
    return ans
def make(name,bits,cap=150,src='folded',rule='sum'):
    ck=torch.load(R/src/'last.pt',map_location='cpu',weights_only=False)
    old=torch.load(C/'jacobian/T6/last.pt',map_location='cpu',weights_only=False)['pi']
    for k,v in ck['old39'].items():
        if isinstance(v,dict):
            n=old[k].shape[0]//2
            v['packed']=pack(old[k][:n] if bits==16 else (old[k]-ck['pi'][k])[:n],bits)
    prev=decode_sym(ck['pi'],ck['old39'],bits)
    if bits==16:
        assert all(torch.equal(v.bfloat16(),prev[k].bfloat16()) for k,v in old.items())
    out=R/name;out.mkdir(exist_ok=True)
    ck['args']['log_dir']=str(out)
    ck['meta'].update(name=name,cap=cap,rule=rule,bits=bits,sym_src=sha(__file__),design='mirror packed previous control, exact new Jacobian, temporal QDA')
    assert not (out/'last.pt').exists()
    torch.save(ck,out/'last.pt')
    (out/'packet.json').write_text(json.dumps(dict(**ck['meta'],bytes=(out/'last.pt').stat().st_size,sha256=sha(out/'last.pt')),indent=2))
if __name__=='__main__':make(sys.argv[1],int(sys.argv[2]))
