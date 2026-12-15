"""Reconstruction of the SpringSim implementation from the official NRI repository.

Upstream: https://github.com/ethanfetaya/NRI/blob/master/data/synthetic_sim.py
GitHub blob SHA: 76ef2ab1bdb3d4d6982cca3da98157746cd552b2
Original authors: Kipf, Fetaya et al. 2018; MIT license.

The source was consulted through a connected GitHub file-read action on
2026-11-14. This file was reconstructed locally because downloading the
upstream bytes failed in this execution environment. Consequently, its file
hash is NOT the upstream hash. We specifically preserve SpringSim's edge
sampling, normalization, bounded forces, elastic-wall rule and leapfrog update.
No changes are made to its physical evolution; comments and typing differ.
"""
import numpy as np

class SpringSim:
    def __init__(self,n_balls=5,box_size=5.,loc_std=.5,vel_norm=.5,
                 interaction_strength=.1,noise_var=0.):
        self.n_balls=n_balls;self.box_size=box_size;self.loc_std=loc_std
        self.vel_norm=vel_norm;self.interaction_strength=interaction_strength
        self.noise_var=noise_var
        self._spring_types=np.array([0.,0.5,1.])
        self._delta_T=.001
        self._max_F=.1/self._delta_T

    def _clamp(self,loc,vel):
        assert np.all(loc<self.box_size*3)
        assert np.all(loc>-self.box_size*3)
        over=loc>self.box_size
        loc[over]=2*self.box_size-loc[over]
        assert np.all(loc<=self.box_size)
        vel[over]=-np.abs(vel[over])
        under=loc<-self.box_size
        loc[under]=-2*self.box_size-loc[under]
        assert np.all(loc>=-self.box_size)
        vel[under]=np.abs(vel[under])
        return loc,vel

    def _energy(self,loc,vel,edges):
        K=.5*(vel**2).sum();U=0
        for i in range(loc.shape[1]):
            for j in range(loc.shape[1]):
                if i!=j:
                    r=loc[:,i]-loc[:,j]
                    dist=np.sqrt((r**2).sum())
                    U+=.5*self.interaction_strength*edges[i,j]*(dist**2)/2
        return U+K

    def sample_trajectory(self,T=10000,sample_freq=10,spring_prob=[1./2,0,1./2]):
        n=self.n_balls
        assert T%sample_freq==0
        T_save=int(T/sample_freq-1)
        edges=np.random.choice(self._spring_types,size=(n,n),p=spring_prob)
        edges=np.tril(edges)+np.tril(edges,-1).T
        np.fill_diagonal(edges,0)
        loc=np.zeros((T_save,2,n));vel=np.zeros((T_save,2,n))
        loc_next=np.random.randn(2,n)*self.loc_std
        vel_next=np.random.randn(2,n)
        v_norm=np.sqrt((vel_next**2).sum(axis=0)).reshape(1,-1)
        vel_next=vel_next*self.vel_norm/v_norm
        loc[0,:,:],vel[0,:,:]=self._clamp(loc_next,vel_next)

        forces_size=-self.interaction_strength*edges
        np.fill_diagonal(forces_size,0)
        F=(forces_size.reshape(1,n,n)*np.concatenate((
            np.subtract.outer(loc_next[0,:],loc_next[0,:]).reshape(1,n,n),
            np.subtract.outer(loc_next[1,:],loc_next[1,:]).reshape(1,n,n)))).sum(axis=-1)
        F[F>self._max_F]=self._max_F
        F[F<-self._max_F]=-self._max_F
        vel_next+=self._delta_T*F
        counter=0
        for i in range(1,T):
            loc_next+=self._delta_T*vel_next
            loc_next,vel_next=self._clamp(loc_next,vel_next)
            if i%sample_freq==0:
                loc[counter,:,:],vel[counter,:,:]=loc_next,vel_next
                counter+=1
            forces_size=-self.interaction_strength*edges
            np.fill_diagonal(forces_size,0)
            F=(forces_size.reshape(1,n,n)*np.concatenate((
                np.subtract.outer(loc_next[0,:],loc_next[0,:]).reshape(1,n,n),
                np.subtract.outer(loc_next[1,:],loc_next[1,:]).reshape(1,n,n)))).sum(axis=-1)
            F[F>self._max_F]=self._max_F
            F[F<-self._max_F]=-self._max_F
            vel_next+=self._delta_T*F
        loc+=np.random.randn(T_save,2,n)*self.noise_var
        vel+=np.random.randn(T_save,2,n)*self.noise_var
        return loc,vel,edges
