import sys
sys.path.append('C:/Users/Lenovo/Desktop/ICTEA/P4/wombat')

#import soapy 
import cupy as np
import numpy
from matplotlib import pyplot as plt


import os
import h5py
import Zernike_cp as Zernike
import opticalPropagation_cp as opticalPropagation
import time
import pdb

def propagate(Uin,ph1,L,D,N,wv,z1,):
    d=L/N
    x,y=np.meshgrid(np.linspace(((-N/2)*d),(N/2)*d,N),np.linspace(((-N/2)*d),(N/2)*d,N))
    fx,fy=np.meshgrid(np.linspace(-1/L*(N/2),1/L*(N/2),N),np.linspace(-1/L*(N/2),1/L*(N/2),N))
    #k=2*numpy.pi/wv
    
    x21,y21,Uout1=opticalPropagation.TF(N,Uin*np.exp(1j*ph1),wv, d, d, z1)
    # x22,y22,Uout2=opticalPropagation.TF(N,Uin*numpy.exp(1j*ph2),wv, d, d, z2)
    return(Uout1)#,Uout2)

def rebin(data_in,B):
    return( data_in.reshape([N//B,B,N//B,B]).swapaxes(1,2).sum(-1).sum(-1) )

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

os.environ['CUDA_VISIBLE_DEVICES']='3'

N = 512 # support array width
L = 25 # size of support [m]
D = 4 # diameter of pupil [m]
wv=1.064e-6 # [m]

nSim=10000
nLayers = 5
nZern = 100
fov_1 = 40 #in arcsec
fov_2 = 60 #in arcsec
#cambiar L si fovs_2 cambia de valor

central_obscuration = False

# z_s=[(0,1.0),(10e3,0.0),] # **DEBUGGING DISTANCES**
# z_defocus=330e3 # defocus added to second beam [m] # 10% further
#z_defocus=-50e3 # 50% further
# z_defocus=-50e3

L0=100 # outer scale [m]
l0=0.01 # inner scale [m]
r0=0.16 # Fried length [m] at 500nm

k=2*np.pi/wv
circ=Zernike.anyZernike(1,N,D/L*N/2.)  #prop.circ(L,N,1*D)
if central_obscuration:
    circ-=Zernike.anyZernike(1,N,1.2/L*N/2.)

index_mask = np.where(circ.ravel())[0]


d=L/N
x,y=np.meshgrid(np.linspace(((-N/2)*d),(N/2)*d,N),np.linspace(((-N/2)*d),(N/2)*d,N))
Uin=circ.copy()

Uthis = Uin.copy()
# backwards_dist=-30e3
# print(f"Propagating from surface by {backwards_dist/1e3:.1f}km")
# Uin_negative=propagate(Uthis,circ*0,L,D,N,wv,backwards_dist)

# Uin=Uin_negative.copy()

#defocus_term=-1*k/2/z_defocus*(x**2+y**2)

index_mask=np.where(circ.reshape(N*N)!=0)[0]
Nbin=2


heights = numpy.linspace(1e3,15e3,1000)

focus = numpy.zeros((nSim,N//Nbin,N//Nbin))
#defocus = numpy.zeros((nSim,N,N))
wombat = numpy.zeros((nSim,N//Nbin,N//Nbin))
h_save = numpy.zeros((nSim,nLayers))
zern_coef = numpy.zeros((nSim,3,nZern))


zern_matrix = np.zeros((nZern,len(index_mask)))
for i in range(nZern):
    zern_matrix[i] = Zernike.anyZernike(i+2,N,D*N/L/2).ravel()[index_mask]
inv_zern_matrix = np.linalg.pinv(zern_matrix)

start=time.time()
for archivo in range(18,20):
    for n in range(nSim):
        if (n+1)%1000==0:print(f'Simulacion {n+1} del archivo {archivo+1}')
    
        ############################# INNER BEAM #############################
        #z_defocus = -25e3
        z_defocus = -2/np.tan(fov_1/3600*np.pi/180) #-9.1e3
        h=np.sort(np.append(1,np.random.choice(heights,nLayers-1)))
        z_s=[(0,0.0)]
        a=0
        for i in range(len(h)):
            if a==h[i]: h[i]+=1
            z_s.append((h[i],1.))
            a=h[i]
        z_s.append((30e3,0.0))
    
        distance_so_far=0
        phases=[make_phase(zzz[1]) if zzz[1]>1e-15 else None for zzz in z_s ]
        phases_1=phases.copy()
        Uthis=Uin.copy()
    
        z_s_defoc=[(0,0.0)]
        for i in range(len(h)):
            z_s_defoc.append((-h[i]*z_defocus/(h[i]-z_defocus),1.)) #new heights 
        # z_s_defoc.append((-prop_height*z_defocus/(prop_height-z_defocus),0.0))
        z_s_defoc.append((-30e3*z_defocus/(30e3-z_defocus),0.0))
    
        assert z_s[-1][1]==0, "Last fractional phase screen power must be zero"
        fraction_phase=sum([tfrac for tz,tfrac in z_s_defoc])
        z_s_defoc=[ (tz,tfrac/fraction_phase) for tz,tfrac in z_s_defoc ] # normalise
        dz_s_defoc= [z_s_defoc[i+1][0]-z_s_defoc[i][0] for i in range(len(z_s_defoc)-1)]
        #np.diff([ tz for tz,tfrac in z_s_defoc])
    
        for i,phase in enumerate(phases):
            if type(phase)==type(None):continue
    
            new_size = int(N*(-z_defocus)/(-z_defocus+z_s_defoc[i][0])) 
            if new_size%2==1: new_size+=1
    
    
            #resample of the beam to keep scales (cutting higher frequencies)
            phases[i] = np.pad(np.fft.ifft2(np.fft.ifftshift(
                np.fft.fftshift(np.fft.fft2(phase))[int((N-new_size)//2):int((N+new_size)//2),int((N-new_size)//2):int((N+new_size)//2)])),
                               ((N//2-new_size//2,N//2-new_size//2),(N//2-new_size//2,N//2-new_size//2)))
            
            phases[i]=phases[i]*np.std(phase)/np.std(phases[i][N//2-new_size//2:N//2+new_size//2,N//2-new_size//2:N//2+new_size//2])
    
        for i,(tz_s,tfrac) in enumerate(z_s_defoc[:-1]):
            # print(f"Propagating from {distance_so_far/1e3:.1f}km a further {dz_s_defoc[i]/1e3:.1f}km")
    
            if tfrac<1e-6: # don't bother adding any phase
                ph=circ*0
                # print("\tNo phase added")
            else:
                ## create phase and scale
                ph=phases[i]*tfrac
                # print(f"\t{tfrac*100:.0f}% phase added")
    
            Uthis=propagate(Uthis,ph,L,D,N,wv,dz_s_defoc[i])
            distance_so_far+=dz_s_defoc[i]
        Ufinal_new=Uthis.copy()
        # print(f"(done at {distance_so_far/1e3:.1f}km) \n")
    
    
        size_of_final_beam=int(N*(30e3-z_defocus)/-z_defocus)
        if size_of_final_beam%2==1: size_of_final_beam+=1
    
        Ufinal_new=np.fft.ifft2(np.fft.ifftshift(np.pad(np.fft.fftshift(np.fft.fft2(Ufinal_new)),
                            (((size_of_final_beam-N)//2,(size_of_final_beam-N)//2),((size_of_final_beam-N)//2,(size_of_final_beam-N)//2)))))
        x1,y1=Ufinal_new.shape
        Ufinal_new=Ufinal_new[(x1-N)//2:(x1+N)//2,(y1-N)//2:(y1+N)//2]*size_of_final_beam/N
    
    
        #################################  OUTER BEAM   ##############################
    
        z_defocus=-2/np.tan(fov_2/3600*np.pi/180)#-7e3
    
        distance_so_far=0
        Uthis=Uin.copy()
    
        z_s_defoc=[(0,0.0)]
        for i in range(len(h)):
            z_s_defoc.append((-h[i]*z_defocus/(h[i]-z_defocus),1.)) #new heights 
        # z_s_defoc.append((-prop_height*z_defocus/(prop_height-z_defocus),0.0))
        z_s_defoc.append((-30e3*z_defocus/(30e3-z_defocus),0.0))
    
        assert z_s[-1][1]==0, "Last fractional phase screen power must be zero"
        fraction_phase=sum([tfrac for tz,tfrac in z_s_defoc])
        z_s_defoc=[ (tz,tfrac/fraction_phase) for tz,tfrac in z_s_defoc ] # normalise
        dz_s_defoc= [z_s_defoc[i+1][0]-z_s_defoc[i][0] for i in range(len(z_s_defoc)-1)]
        #np.diff([ tz for tz,tfrac in z_s_defoc])
    
        for i,phase in enumerate(phases):
            if type(phase)==type(None):continue
    
            new_size = int(N*(-z_defocus)/(-z_defocus+z_s_defoc[i][0])) #new size for the window to keep beam collimated
            if new_size%2==1: new_size+=1
    
            
            phases[i] = np.pad(np.fft.ifft2(np.fft.ifftshift(
                np.fft.fftshift(np.fft.fft2(phase))[int((N-new_size)//2):int((N+new_size)//2),int((N-new_size)//2):int((N+new_size)//2)])),
                               ((N//2-new_size//2,N//2-new_size//2),(N//2-new_size//2,N//2-new_size//2)))
            
            phases[i]=phases[i]*np.std(phase)/np.std(phases[i][N//2-new_size//2:N//2+new_size//2,N//2-new_size//2:N//2+new_size//2])
    
        for i,(tz_s,tfrac) in enumerate(z_s_defoc[:-1]):
            # print(f"Propagating from {distance_so_far/1e3:.1f}km a further {dz_s_defoc[i]/1e3:.1f}km")
    
            if tfrac<1e-6: # don't bother adding any phase
                ph=circ*0
                # print("\tNo phase added")
            else:
                ## create phase and scale
                ph=phases[i]*tfrac
                # print(f"\t{tfrac*100:.0f}% phase added")
    
            Uthis=propagate(Uthis,ph,L,D,N,wv,dz_s_defoc[i])
            distance_so_far+=dz_s_defoc[i]
        Ufinal_defoc_new=Uthis.copy()
        # print(f"(done at {distance_so_far/1e3:.1f}km) \n")
    
    
    
        size_of_final_beam=int(N*(30e3-z_defocus)/-z_defocus)
        if size_of_final_beam%2==1: size_of_final_beam+=1
    
    
        Ufinal_defoc_new=np.fft.ifft2(np.fft.ifftshift(np.pad(np.fft.fftshift(np.fft.fft2(Ufinal_defoc_new)),
                            (((size_of_final_beam-N)//2,(size_of_final_beam-N)//2),((size_of_final_beam-N)//2,(size_of_final_beam-N)//2)))))
        x1,y1=Ufinal_defoc_new.shape
        Ufinal_defoc_new=Ufinal_defoc_new[(x1-N)//2:(x1+N)//2,(y1-N)//2:(y1+N)//2]*size_of_final_beam/N
    
        #################################  TURBULENCE   ##############################
    
    
        for side in range(3):
            p=0
            if side == 0:
                for i in range(len(phases_1)):
                    if type(phases_1[i])==type(None):continue
                    p+=((phases_1[i]*circ-np.mean(phases_1[i]*circ))*z_s_defoc[i][1]).ravel()[index_mask]
    
            else:
                for i in range(len(phases_1)):
                    if type(phases_1[i])==type(None):continue
                    pix=int((N*D/L/2-0)/(0-z_defocus)*h[i-1])
                    ph=np.roll(phases_1[i],-pix,axis=side-1)
                    p+=((ph*circ-np.mean(ph*circ))*z_s_defoc[i][1]).ravel()[index_mask]
            zern_coef[n,side,:]=np.dot(p,inv_zern_matrix).get()
    
        
        focus[n]=(rebin(abs(Ufinal_new)**2,Nbin)).get()
        #defocus[n]=(abs(Ufinal_defoc_new)**2).get()
        wombat[n]=focus[n]+(rebin(abs(Ufinal_defoc_new)**2,Nbin)).get() #defocus[n]
        h_save[n]=h.get()
    end=time.time()
    print(f'Tiempo por simulacion: {(end-start)/nSim}')
    
    print('\nSaving files :)')
    f_save=h5py.File(f'wombat3_{fov_1}{fov_2}_{archivo+1}.hdf5','w')
    dset1 = f_save.create_dataset('wombat',data=wombat.astype('f'))
    dset2 = f_save.create_dataset('focus',data=focus.astype('f'))
    dset1 = f_save.create_dataset('zern_coef',data=zern_coef.astype('f'))
    dset1 = f_save.create_dataset('heights',data=h_save.astype('f'))
    f_save.close()
    print(f'Done! (file number {archivo+1})\n')
    

