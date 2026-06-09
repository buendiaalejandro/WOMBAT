import opticalPropagation
import numpy
import numpy as np
import Zernike_min as Zernike
# import FITS # Not Py3k compatible, also don't use anyway!
from matplotlib import pyplot
# import os
import h5py
import random
import time


N=512 # support array width
L=7 # size of support [m]
D=4 # diameter of pupil [m]
wv=1.064e-6 # [m]
    # \/ first is altitude [m], second is fractional phase screen power
# z_s=[(0,0.0),(1,1.0),(14e3,1.0),(30e3,0.0)] # last fraction must be zero




# z_s=[(0,1.0),(10e3,0.0),] # **DEBUGGING DISTANCES**
# z_defocus=330e3 # defocus added to second beam [m] # 10% further
z_defocus=-100e3 # 50% further

L0=100 # outer scale [m]
l0=0.01 # inner scale [m]
r0=0.12 # Fried length [m] at 500nm
r0_=0.12

# \/ not using these parameters
# delta_z=1000 ##the thickness of atmosphere layer
# delta_t=1e-3 ###the exposure time
# W=20 #watt
# freq=5e3 ##5khz
# eReadNoise=3.

#seed = 18574136
nSim = 25000
nZern = 55
n_layers = 2
noise = False
SNR=10

Nbin = 2

focus_im = np.zeros((nSim,N//Nbin,N//Nbin))
defocus_im = np.zeros((nSim,N//Nbin,N//Nbin))
sum_im = np.zeros((nSim,N//Nbin,N//Nbin))
zern_coef = np.zeros((nSim,nZern))
heights_ = np.zeros((nSim,n_layers))


def propagate(Uin,ph1,L,D,N,wv,z1,):
    d=L/N
    x,y=numpy.meshgrid(numpy.linspace(((-N/2)*d),(N/2)*d,N),numpy.linspace(((-N/2)*d),(N/2)*d,N))
    fx,fy=numpy.meshgrid(numpy.linspace(-1/L*(N/2),1/L*(N/2),N),numpy.linspace(-1/L*(N/2),1/L*(N/2),N))
    #k=2*numpy.pi/wv
    
    x21,y21,Uout1=opticalPropagation.TF(N,Uin*numpy.exp(1j*ph1),wv, d, d, z1)
    # x22,y22,Uout2=opticalPropagation.TF(N,Uin*numpy.exp(1j*ph2),wv, d, d, z2)
    return(Uout1)#,Uout2)





# assert z_s[-1][1]==0, "Last fractional phase screen power must be zero"
# fraction_phase=sum([tfrac for tz,tfrac in z_s])
# z_s=[ (tz,tfrac/fraction_phase) for tz,tfrac in z_s ] # normalise
# dz_s=numpy.diff([ tz for tz,tfrac in z_s])
k=2*numpy.pi/wv
circ=Zernike.anyZernike(1,N,D/L*N/2.)#prop.circ(L,N,1*D)
d=L/N
x,y=numpy.meshgrid(numpy.linspace(((-N/2)*d),(N/2)*d,N),numpy.linspace(((-N/2)*d),(N/2)*d,N))
Uin=circ.copy()
r0*=(wv/500e-9)**(6./5) # scale to wavelength


Uthis = Uin.copy()*1.5
#numpy.random.seed(seed)
backwards_dist=-30e3
print(f"Propagating from surface by {backwards_dist/1e3:.1f}km")
Uin_negative=propagate(Uthis,circ*0,L,D,N,wv,backwards_dist)

Uin=Uin_negative.copy()

defocus_term=-1*k/2/z_defocus*(x**2+y**2)

def make_phase(frac):
## \/ Fourier based Kolmog model
    phz_lo,phz_hi=opticalPropagation.ft_sh_phase_screen(r0,N,L/N,L0,l0)
## \/ Zernike based model     
#     Nzerns=55
#     Zamp_scaling=1
#     random_Z_amps=numpy.random.normal(Zamp_scaling,0,Nzerns)
#     phz_hi=numpy.array( [ random_Z_amps[j]*Zernike.anyZernike(2+j,N,clip=False)
#                      for j in range(Nzerns) ] ).sum(axis=0)
    return( frac*(phz_lo+phz_hi) )

start=time.time()

zernike=np.zeros((nZern,N*N))
for i in range(nZern):
    zernike[i]=Zernike.anyZernike(i+2,N,D/L*N/2.).reshape(N*N)

def rebin(data_in,B):
	return( data_in.reshape([N//B,B,N//B,B]).swapaxes(1,2).sum(-1).sum(-1) )


# numpy.random.seed(seed)
for n in range(nSim):
    print('\nSimulation '+str(n+1)+':\n')
    heights=np.linspace(1e3,15e3,5000)
    h=np.sort(random.choices(heights,k=n_layers-1))          #<------------------
    z_s=[(0,0.0),(1,1.0)]
    # z_s=[(0,0.0)]
    a=0
    for i in range(len(h)):
        if a==h[i]: h[i]+=1
        z_s.append((h[i],1.0))
        a=h[i]
    z_s.append((30e3,0.0))
    
    assert z_s[-1][1]==0, "Last fractional phase screen power must be zero"
    fraction_phase=sum([tfrac for tz,tfrac in z_s])
    z_s=[ (tz,tfrac/fraction_phase) for tz,tfrac in z_s ] # normalise
    dz_s=numpy.diff([ tz for tz,tfrac in z_s])
    
    ##
    distance_so_far=0
    phases=[None for zzz in z_s]
    Uthis=Uin.copy() # the current electric field

    for i,(tz_s,tfrac) in enumerate(z_s[:-1]):
        print(f"Propagating from {distance_so_far/1e3:.1f}km a further {dz_s[i]/1e3:.1f}km")
        if tfrac<1e-6: # don't bother adding any phase
            ph=circ*0
            print("\tNo phase added")
        else:
            ## create phase and scale
            if phases[i] is None:
                phases[i]=make_phase( tfrac )
            ph=phases[i]
            print(f"\t{tfrac*100:.0f}% phase added")
        Uthis=propagate(Uthis,ph,L,D,N,wv,dz_s[i])
        distance_so_far+=dz_s[i]
    Ufinal=Uthis.copy()
    print(f"(done at {distance_so_far/1e3:.1f}km) \n")
    
    #######
    

    distance_so_far=0
    Uthis=Uin.copy() # the current electric field
    for i,(tz_s,tfrac) in enumerate(z_s[:-1]):
        print(f"Propagating from {distance_so_far/1e3:.1f}km a further {dz_s[i]/1e3:.1f}km")
        if i==0:
            ph=defocus_term+0.0
            print("\tDefocus added")
        else:
            ph=circ*0
        if tfrac<1e-6: # don't bother adding any phase
            print("\tNo phase added")
        else:
            ## create phase and scale
            if phases[i] is None:
                phases[i]=make_phase( tfrac )
            ph=phases[i]
            print(f"\t{tfrac*100:.0f}% phase added")
        Uthis=propagate(Uthis,ph,L,D,N,wv,dz_s[i])
        distance_so_far+=dz_s[i]
    Ufinal_defoc=Uthis.copy()
    print(f"(done at {distance_so_far/1e3:.1f}km) \n")
    
    
    
    
    # %matplotlib widget
    # figS=pyplot.figure(2,figsize=(15,5))
    # spsS=figS.subplots(1)
    # spsS.plot(numpy.arange(-N//2,N//2-1),numpy.diff(defocus_term.diagonal()))
    # spsS.plot([-N//2,N//2-1],[-3.14159]*2,'r--')
    # spsS.plot([-N//2,N//2-1],[3.14159]*2,'r--')
    # spsS.plot([-D/L*N/2.,-D/L*N/2.],[-3.14159,3.14159],'r--')
    # spsS.plot([D/L*N/2.,D/L*N/2.],[-3.14159,3.14159],'r--')
    
    
    
    
    
    #%matplotlib widget
    # if 'fig1' in dir(): del fig1
    # fig1=pyplot.figure(1,figsize=(15,5))
    # sps1=fig1.subplots(1,3)

    # im0=sps1[0].imshow( rebin(abs(Ufinal)**2,Nbin), cmap='jet', extent=[-1,1]*2 )
    # sps1[0].set_title(f"z={distance_so_far/1e3:.0f}km")
    Ufinal_defoc_equiv_z=-1/(1/z_defocus-1/z_s[-1][0])
    Ufinal_defoc_scaling=(1-z_s[-1][0]/z_defocus)
    # im1=sps1[1].imshow( rebin(abs(Ufinal_defoc)**2,Nbin)*Ufinal_defoc_scaling**2, cmap='jet', extent=[-1,1]*2 )
    # sps1[1].set_xlim([-Ufinal_defoc_scaling,Ufinal_defoc_scaling])
    # sps1[1].set_ylim([-Ufinal_defoc_scaling,Ufinal_defoc_scaling])
    # sps1[1].set_title(f"z_equiv={Ufinal_defoc_equiv_z/1e3:.0f}km")
    # # im2=sps1[2].imshow( rebin((abs(Ufinal+Ufinal_defoc)**2),Nbin), cmap='jet', extent=[-1,1]*2 )
    # im2=sps1[2].imshow( rebin((abs(Ufinal)**2+abs(Ufinal_defoc)**2),Nbin), cmap='jet', extent=[-1,1]*2 )
    # fig1.colorbar(im0,ax=sps1[0])
    # fig1.colorbar(im1,ax=sps1[1])
    # fig1.colorbar(im2,ax=sps1[2])
    # for i in (0,1,2):
    #     sps1[i].axis([-1,1]*2)
    # fig1.show()
    
    # sps1[0].plot( rebin(abs(Ufinal),Nbin).diagonal() )
    # sps1[1].plot( rebin(abs(Ufinal_defoc),Nbin).diagonal() )
    # sps1[2].plot( rebin(abs(Ufinal)+abs(Ufinal_defoc),Nbin).diagonal() )
    
    
    
    
    
    #%matplotlib widget
    # figP=pyplot.figure(2,figsize=(15,5))
    # spsP=figP.subplots(1,len(phases))
    # for i,phase in enumerate(phases):
    #     if phase is not None:
    #         spsP[i].imshow(phase)
    #         spsP[i].set_title(f"{z_s[i][1]*100:.0f}%")
    # figP.show()
    
    
    
    
    #circ // Zernike.anyZernike(1,N, D/L*N/2.)
    # pyplot.imshow(phases[2]*circ)
    index_mask=np.where(circ.reshape(N*N)!=0)
    
    print('Calculating Zernike coefficients...')
    #mask_v=Zernike.anyZernike(1,506).reshape(506*506)

    #zernike_v=zernike.reshape(55,1024)
    zernike_v=zernike[:,index_mask]
    a=np.zeros((N,N))
    for i,phase in enumerate(phases):
        if phase is not None:
            a+=phase*z_s[i][1]
    a-=np.sum(a*circ)/np.sum(circ)
    zern_coef[n]=np.dot((a*circ).reshape(N*N)[index_mask],np.linalg.pinv(zernike_v))[:,0]
    
    
    
    

    # pyplot.imshow(a*circ)
    # pyplot.colorbar()
    # pyplot.show()
    # a=np.zeros((N,N))
    # for i in range(55):
    #     a+=zern_coef[n,i]*Zernike.anyZernike(i+2,N,D/L*N/2.)
    # pyplot.imshow(a)
    # pyplot.colorbar()
    # pyplot.show()
    # pyplot.imshow(np.abs(phases[2]*circ-a))
    # pyplot.colorbar()
    # pyplot.show()
    
    
    
    
    if noise==False:
        focus_im[n] = rebin(abs(Ufinal)**2,Nbin)
        defocus_im[n] = rebin(abs(Ufinal_defoc)**2,Nbin)*Ufinal_defoc_scaling**2
        sum_im[n] = rebin((abs(Ufinal)**2+abs(Ufinal_defoc*Ufinal_defoc_scaling)**2),Nbin)
        heights_[n] = np.array([ a for (a,b) in z_s[1:-1]])
    #zern_coef[n] = z
    
    
    if noise==True:
        focus_im[n] = np.random.poisson(rebin(abs(Ufinal)**2,Nbin))
        defocus_im[n] =  np.random.poisson(rebin(abs(Ufinal_defoc)**2,Nbin)*Ufinal_defoc_scaling**2)
        sum_im[n] =  np.random.poisson(rebin((abs(Ufinal)**2+abs(Ufinal_defoc*Ufinal_defoc_scaling)**2),Nbin))
        
        
        index_mask_2=np.where(Zernike.anyZernike(1,256,100).ravel())
        focus_im[n]+=np.random.normal(0,np.mean(focus_im[n].ravel()[index_mask_2])/SNR,focus_im[n].shape)
        defocus_im[n]+=np.random.normal(0,np.mean(defocus_im[n].ravel()[index_mask_2])/SNR,defocus_im[n].shape)
        sum_im[n]+=np.random.normal(0,np.mean(sum_im[n].ravel()[index_mask_2])/SNR,sum_im[n].shape)
    print('Done!')

print('\nSaving files')

if noise==True:
    f=h5py.File('wombat3_{}atm_0{}_{}SNR_{}pxls_3.hdf5'.format(n_layers,int(r0_*100),SNR,512//Nbin),'w')
if noise==False:
    #f=h5py.File('wombat2_{}atm_012_{}pxls.hdf5'.format(n_layers,512//Nbin),'w')
    f=h5py.File('simulaciones_para_manuel_1.hdf5','a')
#f['focus_image']=(focus_im[:,int(1024/2-400):int(1024/2+400),int(1024/2-400):int(1024/2+400)]).astype('float32')
#f['defocus_image']=(defocus_im[:,int(1024/2-400):int(1024/2+400),int(1024/2-400):int(1024/2+400)]).astype('float32')
#f['complete_image']=(sum_im[:,int(1024/2-400):int(1024/2+400),int(1024/2-400):int(1024/2+400)]).astype('float32')
dset1 = f.create_dataset(name='focus_image',data=focus_im, dtype='float32')
dset2 = f.create_dataset(name='defocus_image',data=defocus_im, dtype='float32')
dset3 = f.create_dataset(name='complete_image',data=sum_im, dtype='float32')
dset4 = f.create_dataset(name='zern_coef',data=zern_coef, dtype='float32')
dset5 = f.create_dataset(name='heights',data=heights_, dtype='float32')

f.close()

print('\n Saved! :)')

end=time.time()
print('Tiempo por simulacion: '+str(np.round((end-start)/nSim,3))+'s')
