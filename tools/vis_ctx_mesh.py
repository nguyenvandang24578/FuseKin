# -*- coding: utf-8 -*-
"""(§117) Xem du lieu that: khung xuong ctx (vao head) so voi mesh / 17 khop sau VPoser + SMPL (ra khoi head).

KHONG train, KHONG sua model. Voi moi tap: chay --max_samples mau, chon --num_worst mau lech ctx <-> mesh nhieu nhat
+ --num_rand mau ngau nhien; cac mau nay duoc toi uu them z VPoser + root cho bam ctx (nhu fit_vposer cua D4, §116).
Ra 1 file HTML tu chua (mo bang trinh duyet, keo de xoay).

python tools/vis_ctx_mesh.py --cfg <yaml> --ckpt <ckpt> --sets 3dpw,3dpw-oc,3dpw-crowd --gpu 0
"""
import os, sys
sys.path.append('./lib')
sys.path.append('./')
sys.path.append('./main')
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import base64
import json

parser = argparse.ArgumentParser(description='Ve ctx vs mesh cua FuseKin SF')
parser.add_argument('--cfg', type=str, required=True)
parser.add_argument('--ckpt', type=str, required=True)
parser.add_argument('--sets', type=str, default='3dpw,3dpw-oc,3dpw-crowd')
parser.add_argument('--ocpc_mode', type=str, default='all', choices=['all', 'test'])
parser.add_argument('--max_samples', type=int, default=200, help='so mau moi tap de tim mau lech nhat')
parser.add_argument('--num_worst', type=int, default=2)
parser.add_argument('--num_rand', type=int, default=4)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--fit_steps', type=int, default=100)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out', type=str, default='output/vis_ctx_mesh/index.html')
parser.add_argument('--gpu', type=str, default='0')
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from core.config import cfg, update_config
update_config(args.cfg)
assert cfg.MODEL.get('sf_e2e', False), 'tool nay chi cho FuseKin SF (MODEL.sf_e2e True)'

import __init_path  # noqa: F401
from utils.jotr_dataset import get_test_dataset
from utils.img_lifter_tools import pa_errors
from models.ARTS import get_model

JN = ('Pelvis', 'RHip', 'RKnee', 'RAnkle', 'LHip', 'LKnee', 'LAnkle', 'Torso', 'Neck', 'Nose', 'Head',
      'LShoul', 'LElbow', 'LWrist', 'RShoul', 'RElbow', 'RWrist')


def fit_vposer(sm, reg, root, aa0, shape, z0, ctx, steps):
    """Toi uu z VPoser + root cho 17 khop cua mesh bam ctx (giu beta) -> mesh (B, V, 3)."""
    B = aa0.shape[0]
    zero_t = torch.zeros(B, 3, device=aa0.device)

    def mesh_of(z, r):
        body = sm.vposer(z).reshape(B, -1)                                  # (B, 69)
        aa = torch.cat([r, body], dim=1)
        aa = torch.cat([aa[:, :66], torch.zeros_like(aa[:, 66:])], dim=1)   # ban tay = 0 nhu decode
        m, _ = sm.human_model_layer(aa, shape, zero_t)
        return m

    with torch.enable_grad():
        z = z0.detach().clone().requires_grad_(True)
        r = aa0[:, :3].detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([z, r], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            j = torch.einsum('jk,bkc->bjc', reg, mesh_of(z, r))
            j = j - j[:, root:root + 1]
            loss = ((j - ctx) ** 2).sum(-1).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return mesh_of(z, r)


def mm(x):
    """Toa do met -> so nguyen mm (lam file nho)."""
    return np.round(np.asarray(x) * 1000).astype(int).reshape(-1).tolist()


def jpg_b64(img):
    rgb = np.clip(img.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode('ascii')


def aa2mat(a):
    """axis-angle (B, 3) -> ma tran xoay (B, 3, 3) (Rodrigues)."""
    th = torch.norm(a, dim=-1, keepdim=True).clamp_min(1e-8)
    k = a / th
    K = torch.zeros(a.shape[0], 3, 3, device=a.device, dtype=a.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    th = th[..., None]
    return torch.eye(3, device=a.device, dtype=a.dtype)[None] + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def rot_angle_deg(a, b):
    """Goc lech (do) giua 2 xoay axis-angle (B, 3)."""
    R = aa2mat(a).transpose(1, 2) @ aa2mat(b)
    c = ((R.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.acos(c))


@torch.no_grad()
def run_set(name, model, dev):
    sm = model.smpl_model
    cfg.DATASET.pw3d_ocpc_test_only = (args.ocpc_mode == 'test') and name in ('3dpw-oc', '3dpw-pc')
    ds = get_test_dataset(name, None)
    reg = torch.as_tensor(ds.h36m_joint_regressor, dtype=torch.float32, device=dev)
    root = int(getattr(ds, 'h36m_root_joint_idx', 0))
    ev = torch.as_tensor(getattr(ds, 'h36m_eval_joint', (1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16)), device=dev)
    idx = np.arange(len(ds))
    if args.max_samples and args.max_samples < len(ds):
        idx = np.sort(np.random.RandomState(args.seed).choice(len(ds), args.max_samples, replace=False))
    loader = DataLoader(Subset(ds, idx.tolist()), batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.DATASET.workers)

    def j17(mesh):
        j = torch.einsum('jk,bkc->bjc', reg, mesh)
        return j - j[:, root:root + 1], j[:, root:root + 1]

    def mesh_of(aa, shape):
        aa = torch.cat([aa[:, :66], torch.zeros_like(aa[:, 66:])], dim=1)        # ban tay = 0 nhu decode
        m, _ = sm.human_model_layer(aa, shape, torch.zeros(aa.shape[0], 3, device=aa.device))
        return m

    def err14(p, gt):
        return torch.norm(p[:, ev] - gt[:, ev], dim=-1).mean(-1) * 1000, pa_errors(p[:, ev], gt[:, ev])

    keys = ('img', 'aa', 'shape', 'z', 'ctx', 'gt', 'gtm', 'gpose', 'mesh', 'gap', 'ang',
            'e_mesh', 'p_mesh', 'e_root', 'p_root', 'e_body', 'p_body')
    S = {k: [] for k in keys}
    pos = 0
    for inputs, targets, meta in loader:
        img = inputs['img'].to(dev).float()
        B = img.shape[0]
        jm = inputs['joints_mask'].to(dev).float().reshape(B, 17)
        torch.manual_seed(args.seed)
        out = model(img, inputs['joints'].to(dev).float(), is_train=False, joints_mask=jm,
                    cam_bbox=inputs['cam_bbox'].to(dev).float())
        assert out.get('v10_vposer_z') is not None, 'model khong tra v10_vposer_z'
        ctx = out['ctx_3d'].float()
        ctx = ctx - ctx[:, root:root + 1]
        gt_mesh = targets['smpl_mesh_cam'].to(dev).float()
        gt, groot = j17(gt_mesh)                                                  # [vis GT] giu ca mesh GT
        gtm = gt_mesh - groot
        mesh = out['smpl_mesh_cam'].float()
        m17, mroot = j17(mesh)
        gap = torch.norm(m17[:, ev] - ctx[:, ev], dim=-1).mean(-1) * 1000      # lech ctx <-> mesh (mm, 14 khop)
        # [goc xoay] pose GT (he camera 3DPW, cung he voi pose mo hinh) lay tu datalist theo dung thu tu Subset
        gpose = torch.as_tensor(np.stack([np.asarray(ds.datalist[int(i)]['smpl_param']['pose'], dtype=np.float32)
                                          .reshape(-1)[:72] for i in idx[pos:pos + B]]), device=dev)
        pos += B
        aa = out['smpl_pose'].float().reshape(B, -1)
        shape = out['smpl_shape'].float()
        ang = rot_angle_deg(aa[:, :3], gpose[:, :3])
        r17, _ = j17(mesh_of(torch.cat([gpose[:, :3], aa[:, 3:]], 1), shape))   # xoay goc = GT, than = mo hinh
        b17, _ = j17(mesh_of(torch.cat([aa[:, :3], gpose[:, 3:]], 1), shape))   # xoay goc = mo hinh, than = GT
        e_m, p_m = err14(m17, gt)
        e_r, p_r = err14(r17, gt)
        e_b, p_b = err14(b17, gt)
        for k, v in (('img', inputs['img']), ('aa', aa), ('shape', shape), ('z', out['v10_vposer_z'].float()),
                     ('ctx', ctx), ('gt', gt), ('gtm', gtm), ('gpose', gpose), ('mesh', mesh - mroot), ('gap', gap),
                     ('ang', ang), ('e_mesh', e_m), ('p_mesh', p_m), ('e_root', e_r), ('p_root', p_r),
                     ('e_body', e_b), ('p_body', p_b)):
            S[k].append(v.cpu())
    S = {k: torch.cat(v) for k, v in S.items()}

    ang = S['ang']
    summ = {'n': len(idx), 'ang_mean': float(ang.mean()), 'ang_med': float(ang.median()),
            'ang_gt15': float((ang > 15).float().mean() * 100), 'ang_gt30': float((ang > 30).float().mean() * 100)}
    for k in ('mesh', 'root', 'body'):
        summ[k] = [float(S[f'e_{k}'].mean()), float(S[f'p_{k}'].mean())]
    print(f'===> {name} ({len(idx)} mau): goc lech xoay goc TB {summ["ang_mean"]:.1f} do (trung vi {summ["ang_med"]:.1f}, '
          f'>15 do {summ["ang_gt15"]:.1f}%, >30 do {summ["ang_gt30"]:.1f}%)')
    for k, t in (('mesh', 'mo hinh'), ('root', 'xoay goc = GT'), ('body', 'than = GT')):
        print(f'     {t:14s} MPJPE {summ[k][0]:6.2f}  PA {summ[k][1]:6.2f}')

    # chon mau: lech nhat + ngau nhien (khong trung)
    order = torch.argsort(S['gap'], descending=True).tolist()
    worst = order[:args.num_worst]
    rest = order[args.num_worst:]
    rand = np.random.RandomState(args.seed + 1).choice(rest, min(args.num_rand, len(rest)), replace=False).tolist()
    sel = worst + rand
    g = {k: S[k][sel].to(dev) for k in ('aa', 'shape', 'z', 'ctx', 'gt', 'gtm', 'gpose', 'mesh')}
    fit = fit_vposer(sm, reg, root, g['aa'], g['shape'], g['z'], g['ctx'], args.fit_steps)
    _, froot = j17(fit)
    fit = fit - froot
    rmesh = mesh_of(torch.cat([g['gpose'][:, :3], g['aa'][:, 3:]], 1), g['shape'])
    _, rroot = j17(rmesh)
    rmesh = rmesh - rroot
    m17, _ = j17(g['mesh'])
    f17, _ = j17(fit)
    r17, _ = j17(rmesh)

    E = {n: [t.tolist() for t in err14(p, g['gt'])] for n, p in
         (('ctx', g['ctx']), ('mesh', m17), ('fit', f17), ('root', r17))}
    res = []
    for n, s in enumerate(sel):
        res.append({
            'name': f'{name} #{int(idx[s])} ({"lệch ctx nhất" if n < len(worst) else "ngẫu nhiên"})',
            'img': jpg_b64(S['img'][s].numpy()),
            'ctx': mm(g['ctx'][n].cpu()), 'gt': mm(g['gt'][n].cpu()),
            'mj': mm(m17[n].cpu()), 'fj': mm(f17[n].cpu()), 'rj': mm(r17[n].cpu()),
            'mv': mm(g['mesh'][n].cpu()), 'fv': mm(fit[n].cpu()), 'gv': mm(g['gtm'][n].cpu()),
            'rv': mm(rmesh[n].cpu()),
            'ang': round(float(S['ang'][s]), 1),
            'err': {k: [round(v[0][n], 1), round(v[1][n], 1)] for k, v in E.items()},
        })
    return res, summ


HTML = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>FuseKin ctx vs mesh vs GT</title>
<style>
body{font:14px system-ui,sans-serif;margin:12px;background:#f7f7f4;color:#222}
.r{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}
.b{background:#fff;border:1px solid #ddd;border-radius:8px;padding:6px;text-align:center}
canvas{width:340px;height:460px;cursor:grab;display:block;touch-action:none}
p label{margin-right:12px}
table{border-collapse:collapse;margin-top:8px;background:#fff;display:inline-table;vertical-align:top;margin-right:10px}
td,th{border:1px solid #ddd;padding:3px 8px;text-align:right}
</style></head><body>
<h3 style="margin:4px 0">Tổng kết cả tập (mọi mẫu đã chạy, 14 khớp, mm)</h3><div id="sm"></div>
<p><select id="sel"></select>
<label><input type="checkbox" id="cm" checked> mesh</label>
<label><input type="checkbox" id="cc" checked> <b style="color:#0a8f6a">ctx</b></label>
<label><input type="checkbox" id="cg"> <b style="color:#6b55c9">GT (khung 1, 2)</b></label>
<label>độ đậm mesh <input type="range" id="al" min="0.1" max="1" step="0.05" value="0.55"></label></p>
<p>Khung GT đè: <label><input type="checkbox" id="om" checked> <b style="color:#c4570f">khớp mesh mô hình</b></label>
<label><input type="checkbox" id="oc"> <b style="color:#0a8f6a">ctx</b></label>
<label><input type="checkbox" id="of"> <b style="color:#1f6fd1">khớp sau tối ưu</b></label>
<label><input type="checkbox" id="or"> <b style="color:#b0168a">khớp xoay gốc = GT</b></label>
<span style="color:#666">(đường đen = độ lệch tới khớp GT; mọi thứ căn gốc Pelvis, chưa căn PA)</span></p>
<div class="r">
<div class="b">Ảnh crop<br><img id="im" width="280"></div>
<div class="b">Sau VPoser (mô hình)<canvas id="a"></canvas></div>
<div class="b">Sau tối ưu bám ctx (lúc test)<canvas id="b"></canvas></div>
<div class="b">Mô hình, chỉ thay xoay gốc = GT<canvas id="d"></canvas></div>
<div class="b">GT + của mình đè lên<canvas id="c"></canvas></div>
</div>
<div id="ang" style="margin-top:8px;font-weight:600"></div><div id="tb"></div>
<script>
const D=__DATA__;
const P=[-1,0,1,2,0,4,5,0,7,8,9,8,11,12,8,14,15];
const $=i=>document.getElementById(i);
const OR=[110,130,60,100,30,60],GR=[95,110,95,100,150,90];
let k=0,yaw=0,pit=0;
// ve 1 khung: V = dinh mesh (hoac null), tint = mau mesh, layers = [{A, col, dash, to}]
function draw(cv,V,tint,layers){
  const W=340,H=460,d=devicePixelRatio||1;cv.width=W*d;cv.height=H*d;
  const c=cv.getContext('2d');c.scale(d,d);
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pit),sp=Math.sin(pit),s=H/2200;
  // toa do camera: x phai, y xuong, z ra xa
  const pr=(A,i)=>{const x=A[3*i],y=A[3*i+1],z=A[3*i+2],X=x*cy+z*sy,Z=-x*sy+z*cy,Y=y*cp-Z*sp,Z2=y*sp+Z*cp;return[W/2+X*s,H/2+Y*s,Z2]};
  if(V&&$('cm').checked){
    const n=V.length/3,p=new Array(n);for(let i=0;i<n;i++)p[i]=pr(V,i);
    const F=D.faces,T=[];
    for(let i=0;i<F.length;i+=3){const a=p[F[i]],b=p[F[i+1]],e=p[F[i+2]];
      const ux=b[0]-a[0],uy=b[1]-a[1],uz=(b[2]-a[2])*s,vx=e[0]-a[0],vy=e[1]-a[1],vz=(e[2]-a[2])*s;
      const nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx,l=Math.hypot(nx,ny,nz)||1;
      T.push([a[2]+b[2]+e[2],a,b,e,Math.abs(nz)/l])}
    T.sort((x,y)=>y[0]-x[0]);
    const o=document.createElement('canvas');o.width=cv.width;o.height=cv.height;
    const q=o.getContext('2d');q.scale(d,d);
    for(const t of T){const L=t[4];q.fillStyle=q.strokeStyle=`rgb(${tint[0]+tint[1]*L|0},${tint[2]+tint[3]*L|0},${tint[4]+tint[5]*L|0})`;
      q.beginPath();q.moveTo(t[1][0],t[1][1]);q.lineTo(t[2][0],t[2][1]);q.lineTo(t[3][0],t[3][1]);q.closePath();q.fill();q.stroke()}
    c.globalAlpha=+$('al').value;c.drawImage(o,0,0,W,H);c.globalAlpha=1;
  }
  for(const L of layers){
    c.strokeStyle=c.fillStyle=L.col;c.lineWidth=2.5;c.setLineDash(L.dash||[]);
    for(let i=1;i<17;i++){const a=pr(L.A,i),b=pr(L.A,P[i]);c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke()}
    c.setLineDash([]);for(let i=0;i<17;i++){const a=pr(L.A,i);c.beginPath();c.arc(a[0],a[1],3,0,7);c.fill()}
    if(L.to){c.strokeStyle='#000';c.lineWidth=1;
      for(let i=0;i<17;i++){const a=pr(L.A,i),b=pr(L.to,i);c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke()}}
  }
}
function table(S){
  const dist=(A,B,i)=>Math.hypot(A[3*i]-B[3*i],A[3*i+1]-B[3*i+1],A[3*i+2]-B[3*i+2]);
  const e=S.err;
  let h='<table><tr><th>so với GT, 14 khớp (mm)</th><th>MPJPE</th><th>PA</th></tr>';
  for(const [n,t] of [['ctx','khung xương ctx'],['mesh','mesh mô hình'],['root','mô hình, xoay gốc = GT'],['fit','mesh sau tối ưu']])h+=`<tr><td>${t}</td><td>${e[n][0]}</td><td>${e[n][1]}</td></tr>`;
  h+='</table><table><tr><th>khớp (xếp theo mesh ↔ GT)</th><th>mesh ↔ GT</th><th>ctx ↔ GT</th><th>sau tối ưu ↔ GT</th><th>xoay gốc GT ↔ GT</th><th>mesh ↔ ctx</th></tr>';
  [...Array(17).keys()].sort((a,b)=>dist(S.mj,S.gt,b)-dist(S.mj,S.gt,a)).forEach(i=>{
    const m=dist(S.mj,S.gt,i),x=dist(S.ctx,S.gt,i),f=dist(S.fj,S.gt,i);
    const best=Math.min(m,x,f),b=v=>v===best?`<b>${v.toFixed(0)}</b>`:v.toFixed(0);
    h+=`<tr><td>${D.names[i]}</td><td>${b(m)}</td><td>${b(x)}</td><td>${b(f)}</td><td>${dist(S.rj,S.gt,i).toFixed(0)}</td><td>${dist(S.mj,S.ctx,i).toFixed(0)}</td></tr>`});
  $('tb').innerHTML=h+'</table><p style="color:#666">mm, căn gốc Pelvis; đậm = gần GT nhất trong 3 cột đầu.</p>';
}
function render(){
  const S=D.samples[k],G=$('cg').checked?[{A:S.gt,col:'#6b55c9',dash:[4,4]}]:[];
  const side=(cv,V,J)=>draw(cv,V,OR,[...G,...($('cm').checked?[{A:J,col:'#a84a0a'}]:[]),
    ...($('cc').checked?[{A:S.ctx,col:'#0a8f6a',to:J}]:[])]);
  side($('a'),S.mv,S.mj);side($('b'),S.fv,S.fj);side($('d'),S.rv,S.rj);
  draw($('c'),S.gv,GR,[{A:S.gt,col:'#6b55c9'},
    ...($('om').checked?[{A:S.mj,col:'#c4570f',to:S.gt}]:[]),
    ...($('oc').checked?[{A:S.ctx,col:'#0a8f6a',to:S.gt}]:[]),
    ...($('of').checked?[{A:S.fj,col:'#1f6fd1',to:S.gt}]:[]),
    ...($('or').checked?[{A:S.rj,col:'#b0168a',to:S.gt}]:[])]);
}
function pick(i){k=i;const S=D.samples[k];$('im').src=S.img;table(S);
  $('ang').textContent=`Lệch góc xoay gốc (mô hình vs GT): ${S.ang}°`;render()}
{let h='<table><tr><th>tập</th><th>n</th><th>lệch xoay gốc TB / trung vị (°)</th><th>&gt;15° / &gt;30°</th><th>mô hình</th><th>xoay gốc = GT</th><th>thân = GT (giữ xoay gốc)</th></tr>';
 for(const [n,v] of Object.entries(D.summ)){const f=a=>a[0].toFixed(1)+' / '+a[1].toFixed(1);
  h+=`<tr><td>${n}</td><td>${v.n}</td><td>${v.ang_mean.toFixed(1)} / ${v.ang_med.toFixed(1)}</td><td>${v.ang_gt15.toFixed(0)}% / ${v.ang_gt30.toFixed(0)}%</td><td>${f(v.mesh)}</td><td>${f(v.root)}</td><td>${f(v.body)}</td></tr>`}
 $('sm').innerHTML=h+'</table><p style="color:#666">MPJPE / PA. Cột xoay gốc / thân = GT: thay một phần pose bằng GT, giữ β mô hình.</p>'}
D.samples.forEach((s,i)=>$('sel').add(new Option(s.name,i)));
$('sel').onchange=e=>pick(+e.target.value);
['cm','cc','cg','al','om','oc','of','or'].forEach(i=>$(i).oninput=render);
let busy=false;
for(const id of['a','b','c','d']){const cv=$(id);let p=null;
  cv.onpointerdown=e=>{p=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId)};
  cv.onpointerup=cv.onpointercancel=()=>p=null;
  cv.onpointermove=e=>{if(!p)return;yaw+=(e.clientX-p[0])*.01;pit+=(e.clientY-p[1])*.006;p=[e.clientX,e.clientY];
    if(!busy){busy=true;requestAnimationFrame(()=>{busy=false;render()})}}}
pick(0);
</script></body></html>
"""


def main():
    dev = torch.device('cuda')
    model = get_model(num_joint=17, embed_dim=cfg.MODEL.hpe_dim).to(dev)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    st = {(k[7:] if k.startswith('module.') else k): v for k, v in ck['model_state_dict'].items()}
    missing, unexpected = model.load_state_dict(st, strict=False)
    print(f'===> nap {args.ckpt} (epoch {ck.get("epoch")}) | thieu {len(missing)} | thua {len(unexpected)} key')
    model.eval()
    faces = model.smpl_model.human_model_layer.th_faces.cpu().numpy().reshape(-1).tolist()
    samples, summ = [], {}
    for name in [s.strip() for s in args.sets.split(',') if s.strip()]:
        r, sm_ = run_set(name, model, dev)
        samples += r
        summ[name] = sm_
    data = json.dumps({'faces': faces, 'names': JN, 'samples': samples, 'summ': summ}, separators=(',', ':'))
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(os.path.join(os.path.dirname(args.out) or '.', 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summ, f, indent=2)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(HTML.replace('__DATA__', data))
    print('===> luu', args.out)


if __name__ == '__main__':
    main()
