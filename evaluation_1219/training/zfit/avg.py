from r3 import *
@torch.no_grad()
def average(name,parts):
 m=load('xy5')
 for param in (m.actor.mu.weight,m.actor.mu.bias):param[2].zero_()
 for k,alpha in parts.items():
  p=load(k)
  for a,b in zip(m.actor.mu.parameters(),p.actor.mu.parameters()):a[2].add_(b[2],alpha=alpha)
 m.save(W/(name+'.zip'),exclude=['demos'])
average('rb1',{'ra5':.6,'rz7':.4})
average('rb2',{'ra5':.65,'xy5':.35})
average('rb3',{'ra5':.5,'ra1':.35,'xy5':.15})
