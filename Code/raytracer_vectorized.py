#%%
import numpy as np  
import sympy as sp
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from PIL import Image
import multiprocessing as mp
from raytracer import Spacetime, AccretionDisk
import imageio.v2 as imageio
from joblib import Parallel, delayed


class SpacetimeVectorized(Spacetime):
    def get_dt(self, values):
        t, r, th, ph, dr, dth, dph = values
        g = np.array(self.num_metric(t, r, th, ph), dtype=float)
        A = g[0, 0]
        B = 2*g[0, 3]*dph
        C = g[1, 1]*dr**2 + g[2, 2]*dth**2 + g[3, 3]*dph**2
        disc = np.sqrt(B*B - 4*A*C)
        return np.minimum((-B + disc)/(2*A), (-B - disc)/(2*A)) #np.maximum is the vector version of np.max.


    def solve_geodesic_eq(self, Y0, tau_span = (0, 1000), R_escape = 100): 
        N = Y0.shape[1]   

        def f(tau, Y):
            Y = Y.reshape(8, N) #Solve ivp needs Y to be 1D. So, f(tay, Y) has to take Y as 1D. But we just reshape it inside
            r = Y[1]

            active = (r > self.horizon) & (r < R_escape)

            dY = np.zeros((8, N))

            if np.any(active): #We look up the active rays, and continue their integration
                Y_active = Y[:, active]
                d2t, d2r, d2theta, d2phi = self.num_geodesic_eq(*Y_active)
                dY[0:4, active] = Y_active[4:8]
                dY[4:8, active] = np.vstack((d2t, d2r, d2theta, d2phi))
            
            return dY.ravel() #Solve ivp needs output to be 1D
        

        def hit_horizon_or_escaped(tau, Y):
            r = Y.reshape(8, N)[1]
            active = (r > self.horizon) & (r < R_escape)
            if np.any(active):
                return 1
            else:
                return -1
        hit_horizon_or_escaped.terminal = True
        hit_horizon_or_escaped.direction = -1
        

        sol = solve_ivp(f, t_span = tau_span, y0 = Y0.ravel(), 
                        events=[hit_horizon_or_escaped], method='RK45', 
                        rtol=1e-6, atol=1e-6)

        return sol
    


class SchwarzschildMetric(SpacetimeVectorized):
    def __init__(self, M):
        super().__init__(M)
        self.horizon = 2*self.M + 1e-4
    def metric(self):
        if self.g is not None:
            return self.g
        #Work in SymPy
        
        g = sp.zeros(4,4)

        r, theta = self.coordinates[1:3]
        r_s = 2*self.M

        f = (1 - r_s/r)
        
        g[0, 0] = -f
        g[1, 1] = 1/f
        g[2, 2] = r**2
        g[3, 3] = r**2 * sp.sin(theta)**2
        
        self.g = g
        return g

class KerrMetric(SpacetimeVectorized):
    def __init__(self, M, a = 0.5):
        self.a = a
        super().__init__(M)
        self.horizon = self.M + np.sqrt(self.M**2 - self.a**2) + 1e-4
    
    def metric(self):
        if self.g is not None:
            return self.g
        #Work in SymPy
        a = self.a
        g = sp.zeros(4,4)

        r, theta = self.coordinates[1:3]
        r_s = 2*self.M

        sigma = r**2 + (a*sp.cos(theta))**2
        delta = r**2 - r_s*r + a**2

        C = r_s*r/sigma

        g[0,0] = -(1 - C)
        g[1,1] = sigma/delta
        g[2,2] = sigma
        g[3,3] = (r**2 + a**2 + C * (a*sp.sin(theta))**2) * sp.sin(theta)**2
        g[0,3] = -C*a*sp.sin(theta)**2
        g[3, 0] = g[0,3]

        self.g = g
        return g


class RayTracer:
    def __init__(self, spacetime, img_shape, pixel_size, background, focal_lenght = 1, R_cam = 100, theta_cam = np.pi/2, disk = None):
        self.image = None
        self.spacetime = spacetime
        self.height, self.width = img_shape
        self.W = pixel_size
        self.bck = np.array(Image.open(background).convert("RGB"))/255 #Ensure that its in RGB format (0, 1).
        self.f = focal_lenght
        self.R_cam, self.theta_cam, self.phi_cam = (R_cam, theta_cam, 0)
        self.disk = disk

        self.rhat = np.array([np.sin(self.theta_cam)*np.cos(self.phi_cam), np.sin(self.theta_cam)*np.sin(self.phi_cam), np.cos(self.theta_cam)])
        self.thetahat = np.array([np.cos(self.theta_cam)*np.cos(self.phi_cam), np.cos(self.theta_cam)*np.sin(self.phi_cam), -np.sin(self.theta_cam)])
        self.phihat = np.array([-np.sin(self.phi_cam), np.cos(self.phi_cam), 0])

        
    def pixel_coord(self):
        Y, Z = np.meshgrid(np.arange(self.width), np.arange(self.height))
        return Y.ravel(), Z.ravel() #The i'th value of Y is the y coordinate of the i'th pixel. Similar for Z

    def ray_directions(self, Y, Z):
        U = Y - self.width//2 #All horizontal positions
        V = Z - self.height//2 #All vertical positions

        W = self.W

        "For the i'th pixel, we want to find k-vector (3D vec). Since we have N pixels, this K has shape (3, N)"
        K = (-self.f*self.rhat.reshape(3, 1)
             - W*np.outer(self.thetahat, V) #np.outer makes the outer product. Takes theta-vector and multiply it onto every v in V. Rerturns a (3, N)
             + W*np.outer(self.phihat, U) )
        
        "K is a matrix with 3 rows and N colums. The i'th column is the k-vector for i'th pixel"

        Khat = K/np.linalg.norm(K, axis = 0)
        "Khat is a matrix with 3 rows and N colums. The i'th column is the khat for i'th pixel"
        return Khat
    
    def init_velocities(self, Khat):
        # This automatically computes the dot product of the vector with each of the N columns of Khat
        g = np.array(self.spacetime.num_metric(0, self.R_cam, self.theta_cam, self.phi_cam))
        dr = (self.rhat @ Khat)/np.sqrt(g[1, 1]) #Returns (N, ) array
        dtheta = (self.thetahat @ Khat)/np.sqrt(g[2, 2]) #self.R_cam
        dphi = (self.phihat @ Khat)/np.sqrt(g[3, 3]) #(self.R_cam*np.sin(self.theta_cam))
        dt = self.spacetime.get_dt([0, self.R_cam, self.theta_cam, self.phi_cam, dr, dtheta, dphi])

        return dt, dr, dtheta, dphi

    def ray_initial_conditions(self):
        Y, Z = self.pixel_coord()

        Khat = self.ray_directions(Y, Z)

        dt, dr, dtheta, dphi = self.init_velocities(Khat)
       
        Y0 = np.vstack((np.zeros(len(Y)), 
                       np.full(len(Y), self.R_cam),
                       np.full(len(Y), self.theta_cam),
                       np.full(len(Y), self.phi_cam),
                       dt,
                       dr,
                       dtheta,
                       dphi))
        
        #Y0 is an (8, N) array. For each pixel, we have their 8 init-values. #For 1 pixel it was [0, self.R_cam, self.theta_cam, self.phi_cam, dt, dr, dtheta, dphi]
        return Y0 
    
    
    def UV_mapping(self, thetas, phis):
        thetas = np.mod(thetas, 2*np.pi) #wrap into 0 to 2π
        
        #This code below ensures thetas is in (0, pi)
        condition = thetas > np.pi
        thetas = np.where(condition, 2*np.pi - thetas, thetas)
        phis = phis + condition * np.pi


        phis = np.mod(phis, 2*np.pi) #Now ensuring phis is in (0, 2pi)

        Us = phis/ (2*np.pi)   #UV-mapping. Needs number between 0,1
        Vs = thetas / np.pi    #UV-mapping. Needs number between 0,1 

        return Us, Vs     
    
    def trace_photons(self, Y0_chunk):
        N = Y0_chunk.shape[1]

        R_escaped = 2*self.R_cam
        sol = self.spacetime.solve_geodesic_eq(Y0_chunk, tau_span = (0, 10*self.R_cam), 
                                            R_escape = R_escaped)

        
        sol.y = sol.y.reshape(8, N, -1)
        rvals = sol.y[1]
        thetas = sol.y[2]
        phis = sol.y[3]

        RGB = np.zeros((N, 3))
        thetas_f = np.full(N, np.nan)
        phis_f = np.full(N, np.nan)
        hit_disk = np.zeros(N, dtype=bool) #Needed if there is no disk

        #Treat disk:
        if self.disk is not None:
            cos_th = np.cos(thetas)
            c0, c1 = cos_th[:, :-1], cos_th[:, 1:] #We look at every step and its next one and compare

            ray, step = np.nonzero(c0*c1 <= 0) #Every crossing is found here
            a, b = c0[ray, step], c1[ray, step]
            d = a-b
            frac = np.where( d != 0, a/np.where(d == 0, 1.0, d), 0.0)

            rstart = rvals[ray, step]
            r_cross = rstart + (rvals[ray, step + 1] - rstart)*frac #Linear interpolation #rvals at every crossings

            inside_disk = self.disk.hit_disk(r_cross) 
            ray, r_cross = ray[inside_disk], r_cross[inside_disk]

            hit_rays, first = np.unique(ray, return_index=True)   # first crossing per ray
            hit_disk[hit_rays] = True
            RGB[hit_rays] = np.outer(self.disk.intensity(r_cross[first]), [1.0, 0.6, 0.2])


        escaped = (~hit_disk) & (rvals[:, -1] > self.spacetime.horizon) #(~hit_disk) & (rvals[:, -1] >= R_escaped)

        if np.any(escaped):
            #position of the ray:
            r_end, theta_end, phi_end = rvals[escaped, -1], thetas[escaped, -1], phis[escaped, -1]
            
            #speeds of the the ray: This is the vector that we want to find theta and phi for:
            dr_end, dtheta_end, dphi_end = sol.y[5][escaped, -1], sol.y[6][escaped, -1], sol.y[7][escaped, -1]

            vx = np.sin(theta_end)*np.cos(phi_end)*dr_end + r_end*np.cos(theta_end)*np.cos(phi_end)*dtheta_end - r_end*np.sin(theta_end)*np.sin(phi_end)*dphi_end
            vy = dr_end*np.sin(theta_end)*np.sin(phi_end) + r_end*dtheta_end*np.cos(theta_end)*np.sin(phi_end) + r_end*np.sin(theta_end)*np.cos(phi_end)*dphi_end
            vz = dr_end*np.cos(theta_end) - r_end*dtheta_end*np.sin(theta_end)
            vel = np.array([vx, vy, vz])
            vel = vel/np.linalg.norm(vel, axis = 0)

            #Angles for velocity-vector:
            theta_v_final, phi_v_final = np.arccos(vel[2]), np.arctan2(vel[1], vel[0])

            u,v = self.UV_mapping(theta_v_final, phi_v_final)
            rows_bck = (v*self.bck.shape[0]).astype(int)
            cols_bck = (u*self.bck.shape[1]).astype(int)

            RGB[escaped] = self.bck[rows_bck, cols_bck]
            thetas_f[escaped] = theta_v_final
            phis_f[escaped] = phi_v_final
        
        return RGB, thetas_f, phis_f

    
    def render_image(self, chunk_size = 500):
        if self.image is not None:
            return self.image
        
        Y0 = self.ray_initial_conditions()

        image_flat = np.zeros((Y0.shape[1], 3)) #NxNx3 matrix. For each pixel in the NxN image, we have 3 values. How much Red, Green and Blue
        theta_grid = np.full(Y0.shape[1], np.nan)
        phi_grid = np.full(Y0.shape[1], np.nan)


        for i in range(0, Y0.shape[1], chunk_size):
            Y0_chunk = Y0[:, i : i + chunk_size] #Take coloum from i'th and i+chunksize
            
            #Trac chunk of rays
            RGB, thetas_f, phis_f = self.trace_photons(Y0_chunk)

            #The pixels, that we trace
            image_flat[i : i + chunk_size] = RGB
            theta_grid[i : i + chunk_size] = thetas_f
            phi_grid[i : i + chunk_size] = phis_f


        self.theta_grid = theta_grid.reshape(self.height, self.width)
        self.phi_grid = phi_grid.reshape(self.height, self.width)
        image = image_flat.reshape(self.height, self.width, 3)
        self.image = np.rot90(image, 2) #Mirror the image
        return self.image


    @staticmethod
    def _chunk_worker(Y0_chunk):
        return RayTracer.current.trace_photons(Y0_chunk)

    def render_image_parallel(self, chunk_size, processes=3):

        Y0 = self.ray_initial_conditions()
        N = Y0.shape[1]

        chunks = [Y0[:, i : i + chunk_size] for i in range(0, N, chunk_size)]

        results = Parallel(n_jobs=processes)(delayed(self.trace_photons)(c) for c in chunks)
        
        RGBs, thetas_f, phis_f = zip(*results)
        image_flat = np.vstack(RGBs)
        
        theta_grid = np.concatenate(thetas_f)
        phi_grid = np.concatenate(phis_f)

        self.theta_grid = theta_grid.reshape(self.height, self.width)
        self.phi_grid = phi_grid.reshape(self.height, self.width)
        image = image_flat.reshape(self.height, self.width, 3)
        self.image = np.rot90(image, 2) #Mirror the image
        return self.image

#%%


M = 1
a = 0.95
spacetime = SchwarzschildMetric(M=M)
disk = AccretionDisk(4.2*M, 30*M)

H = 1040 #608
W = 1040 #1040
fov = np.radians(60)
f=1
pixel_size = 2*f*np.tan(fov/2) /W
theta_cam = np.radians(90)
chunk_size = 1000


raytracer = RayTracer(spacetime = spacetime,
                      img_shape=(H, W), 
                      pixel_size=pixel_size,
                      background='Backgrounds/stars.jpg',
                      R_cam=20,
                      theta_cam=theta_cam,
                      disk=None)

image = raytracer.render_image_parallel(chunk_size=chunk_size, processes=5)

save_picture = True
save_picture_with_axis = True

plot = False
plot_with_axis = True


# Save image without axes
if save_picture:
    plt.imsave(
        f'schbh_{M}M_mw_img{H}_{W}_fov{np.degrees(fov):.0f}_cs{chunk_size}.png',
        image
    )

# Save image with axes
if save_picture_with_axis:
    half_w = raytracer.R_cam * pixel_size * W / (2*f) / M
    half_h = half_w * H / W

    fig, ax = plt.subplots()
    ax.imshow(image, extent=[-half_w, half_w, -half_h, half_h])
    ax.set_xlabel('y [Mass]')
    ax.set_ylabel('z [Mass]')

    fig.savefig(
        f'schbh_axis_{M}M_mw_img{H}_{W}_fov{np.degrees(fov):.0f}_cs{chunk_size}.png',
        dpi=300,
        bbox_inches='tight')
    plt.close(fig)


# Plot image without axes
if plot:
    plt.figure()
    plt.imshow(image)
    plt.show()


# Plot image with axes
if plot_with_axis:
    half_w = raytracer.R_cam * pixel_size * W / (2*f) / M
    half_h = half_w * H / W

    fig, ax = plt.subplots()
    ax.imshow(image, extent=[-half_w, half_w, -half_h, half_h])
    ax.set_xlabel('y [Mass]')
    ax.set_ylabel('z [Mass]')
    plt.show()


#%%
#This function works for disk = None. Fix np.nan for disk = True if want
def frame(k, raytracer, dphi = 0.5):
    dphi = np.radians(dphi)
    H, W = raytracer.height, raytracer.width
    thetas, phis = raytracer.theta_grid, raytracer.phi_grid
    escaped = ~np.isnan(thetas) #True if a pixel is not nan


    u,v = raytracer.UV_mapping(thetas[escaped], phis[escaped] + k*dphi)
    rows = (v*raytracer.bck.shape[0]).astype(int)
    cols = (u*raytracer.bck.shape[1]).astype(int)


    img = np.zeros((H, W, 3), dtype=np.uint8)

    img[escaped] = (raytracer.bck[rows, cols]*255).astype(np.uint8)
    return np.rot90(img, 2)



def make_animation(filename, frames, fps, raytracer, dphi):
    with imageio.get_writer(filename, fps = fps) as writer:
        for i in range(frames):
            writer.append_data(frame(i, raytracer, dphi))



fps = 48
dphi = 0.1 #Degrees
frames = int(180 / dphi)
filename = f'anim_schbh_{M}M_mw_img{H}_{W}_fov{np.degrees(fov):.0f}_cs{chunk_size}_fps{fps}_dphi{dphi}.mp4'

make_animation(filename, frames, fps, raytracer, dphi)


