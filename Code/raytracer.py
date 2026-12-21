#%%
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from PIL import Image
import multiprocessing as mp

class Spacetime:
    def __init__(self, M):
        self.M = M
        self.g = None
        self.dg = None
        self.Gamma = None
        self.coordinates = sp.symbols('t, r, theta, phi')
        self.velocities = sp.symbols('dt, dr, dtheta, dphi')

        #Metric as function of coordinates:
        self.num_metric = sp.lambdify(self.coordinates, self.metric(), 'numpy', cse = True)

        #Geodesic equation as function of coordinates and velocities:
        self.num_geodesic_eq = sp.lambdify(list(self.coordinates + self.velocities), 
                                           self.geodesic_eq(), modules = 'numpy', cse = True)


    def metric_derrivative(self):
        if self.dg is not None:
            return self.dg
        
        g = self.metric() #calls the metric function from the child class
        coord = self.coordinates

        dg = sp.MutableDenseNDimArray.zeros(4, 4, 4) #4x4x4 tensor

        for mu in range(4): #row in g
            for nu in range(mu, 4): #coloumn in g
                for lamb in range(4): #with respect to this coordinates
                    d = sp.diff(g[mu, nu], coord[lamb])
                    dg[mu, nu, lamb] = d
                    dg[nu, mu, lamb] = d
        
        self.dg = dg
        return dg


    def christoffel(self):
        if self.Gamma is not None:
            return self.Gamma

        g_inv = self.metric().inv()
        dg = self.metric_derrivative()
        Gamma = sp.MutableDenseNDimArray.zeros(4,4,4)


        for lamb in range(4):
            for mu in range(4):
                for nu in range(mu, 4): #Calculate only the upper half (symmetry)
                    term = 0
                    for alpha in range(4):
                        term += g_inv[lamb, alpha]*(dg[alpha, nu, mu] 
                                                  + dg[alpha, mu, nu]
                                                  - dg[mu, nu, alpha])
                    val = 1/2 * term
                    Gamma[lamb, mu, nu] = val
                    Gamma[lamb, nu, mu] = val

        self.Gamma = Gamma
        return Gamma


    def geodesic_eq(self):
        "Returns the 4 second order differential equations"
        Gamma = self.christoffel()
        dx = self.velocities
        equations = []

        for lamb in range(4):
            
            term = 0 #d2x/dx2

            for mu in range(4):
                for nu in range(4):
                    term += Gamma[lamb, mu, nu]*dx[mu]*dx[nu]

            equations.append(-term)
        
        return equations #for acceleration


    def check_normalization(self, y0, particle = 'photon'):
        "Checks if y0 satisfy normalization"
        x0 = y0[:4]
        v0 = y0[4:]

        g0 = self.num_metric(*x0)

        norm = g0 @ v0 @ v0
        
        if particle == 'photon':
            target = 0
        else:
            target = -1
        return np.isclose(norm, target, atol = 1e-8)

    
    def get_dt(self, values):
        t, r, th, ph, dr, dth, dph = values
        g = np.array(self.num_metric(t, r, th, ph), dtype=float)
        A = g[0, 0]
        B = 2*g[0, 3]*dph
        C = g[1, 1]*dr**2 + g[2, 2]*dth**2 + g[3, 3]*dph**2
        disc = np.sqrt(B*B - 4*A*C)
        return max((-B + disc)/(2*A), (-B - disc)/(2*A)) 


    def solve_geodesic_eq(self, initial_condition, tau_span = (0, 1000), R_escape = 100):        
        def f(tau, y):
            return np.concatenate((y[4:], self.num_geodesic_eq(*y))) #[dt, dr, dtheta, dphi, d2t, d2r, d2theta, d2phi]
        
        def hit_horizon(tau, y):
            return y[1] - self.horizon
        
        hit_horizon.terminal = True  
        hit_horizon.direction = -1 #Serches for zero where function goes from positive to negative
        
        def escaped(tau, y):
            return y[1] - R_escape
        
        escaped.terminal = True #Stops the integration if this event happens
        escaped.direction = 1

        def hit_accretion(tau, y):
            return np.cos(y[2]) #We assume that the accretion is in the xy plane. 
        
        hit_accretion.terminal = False #Dont stop the integrating tracing after this # We need to check if 


        sol = solve_ivp(f, t_span = tau_span, y0 = initial_condition, 
                        events=[hit_horizon, escaped, hit_accretion], method='RK45', 
                        rtol=1e-5, atol=1e-5)

        return sol
    
    def plot(self, ax, sol, bh = True):
        rs = sol.y[1]
        thetas = sol.y[2]
        phis = sol.y[3]

        #Convert to cartesian
        xs = rs*np.sin(thetas)*np.cos(phis)
        ys = rs*np.sin(thetas)*np.sin(phis)

        if bh:
            hole = plt.Circle((0,0), 2*self.M, color = 'k', fill = True)
            ax.add_patch(hole)

        ax.plot(xs,ys, color = 'gold')    
        ax.set_xlim(-rs[0], rs[0])
        ax.set_ylim(-rs[0], rs[0])
        ax.set_aspect('equal')
        ax.grid(alpha = 0.3)


class SchwarzschildMetric(Spacetime):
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


class KerrMetric(Spacetime):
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

class AccretionDisk:
    def __init__(self, r_in, r_out):
        self.r_in = r_in
        self.r_out = r_out
    
    def hit_disk(self, r):
        return (r > self.r_in) & (r < self.r_out) #self.r_in < r < self.r_out
    
    def doppler_factor(self):
        pass
    
    def intensity(self, r):
        base = (r / self.r_in) ** -1.5
        edge = np.clip((self.r_out - r) / 10, 0, 1)
        return base * edge


class RayTracer:
    def __init__(self, spacetime, img_shape, pixel_size, background, focal_lenght = 1, R_cam = 100, theta_cam = np.pi/2, disk = None):
        self.image = None
        self.spacetime = spacetime
        self.height, self.width = img_shape
        self.pixel_size = pixel_size
        self.bck = np.array(Image.open(background).convert("RGB")) #Ensure that its in RGB format.
        self.f = focal_lenght
        self.R_cam, self.theta_cam, self.phi_cam = (R_cam, theta_cam, 0)
        self.disk = disk

        self.rhat = np.array([np.sin(self.theta_cam)*np.cos(self.phi_cam), np.sin(self.theta_cam)*np.sin(self.phi_cam), np.cos(self.theta_cam)])
        self.thetahat = np.array([np.cos(self.theta_cam)*np.cos(self.phi_cam), np.cos(self.theta_cam)*np.sin(self.phi_cam), -np.sin(self.theta_cam)])
        self.phihat = np.array([-np.sin(self.phi_cam), np.cos(self.phi_cam), 0])

        
    
    def ray_initial_condition(self, pixel_pos):
        y,z = pixel_pos

        #Offset pixels, so (y,z) = (0,0) is the center in our array
        u = y - self.width//2
        v = z - self.height//2

        W = self.pixel_size #Distance between two pixels horisontally.

        #Find khat for that given pixel
        k = -self.f*self.rhat - W*v*self.thetahat + W*u*self.phihat #Remember that W*u and W*v are arclenghts. 
        khat = k/np.linalg.norm(k)

        #How much of the photon changes in r, theta and phi direction 
        '''We should actaully have included the metric here but if R>>2M, then space is flat'''
        dr = np.dot(khat, self.rhat)
        dtheta = np.dot(khat, self.thetahat)/self.R_cam
        dphi = np.dot(khat, self.phihat)/(self.R_cam*np.sin(self.theta_cam))

        dt = self.spacetime.get_dt([0, self.R_cam, self.theta_cam, self.phi_cam, dr, dtheta, dphi])

        return [0, self.R_cam, self.theta_cam, self.phi_cam, dt, dr, dtheta, dphi]
    
    def trace_photon(self, y0):
        sol = self.spacetime.solve_geodesic_eq(y0, tau_span = (0, 10*self.R_cam), 
                                               R_escape = 2*self.R_cam)
        
        if self.disk is not None:
            for events in sol.y_events[2]: #Event function can be triggered multiple times.
                r = events[1]
                if self.disk.hit_disk(r):
                    intensity = self.disk.intensity(r)
                    return intensity*np.array([1.0, 0.6, 0.2]) #RGB in (0, 1)
    
        
        captured = sol.y_events[0].size > 0
        escaped = sol.y_events[1].size > 0

        if captured or not escaped:
            return None
        
        theta_final, phi_final = sol.y[2][-1], sol.y[3][-1]  

        u,v = self.UV_mapping(theta_final, phi_final)

        row = int(v*self.bck.shape[0])
        col = int(u*self.bck.shape[1])

        return self.bck[row, col]/255 #Each color has value (0,255). But we want (0,1).
    
    def UV_mapping(self, theta, phi):
        theta = np.mod(theta, 2*np.pi) #wrap into 0 to 2π
        
        #This code below ensures theta is in (0, pi).
        if theta > np.pi:                       #went past a pole
            theta = 2*np.pi - theta       #come back up the other side
            phi += np.pi                        #We shift phi to be on the correct part of the globe
        
        phi = np.mod(phi, 2*np.pi) #Now ensuring phi is in (0, 2pi)

        u = phi/ (2*np.pi)   #UV-mapping. Needs number between 0,1
        v = theta / np.pi    #UV-mapping. Needs number between 0,1 

        return u, v     
    

    def render_image(self):
        if self.image is not None:
            return self.image
        
        image = np.zeros((self.height, self.width, 3)) #NxNx3 matrix. For each pixel in the NxN image, we have 3 values. How much Red, Green and Blue
        for z in range(self.height): 
            for y in range(self.width):
                y0 = self.ray_initial_condition((y,z))
                RGB = self.trace_photon(y0)
                if RGB is None:
                    continue
    
                image[z, y] = RGB 

        self.image = image
        return image

    "With multiprocessing:"

    def render_row(self, z):
        row = np.zeros((self.width, 3))
        for y in range(self.width):
            y0 = self.ray_initial_condition((y,z))
            RGB = self.trace_photon(y0)
            if RGB is not None:
                row[y] = RGB
        
        return z, row
    

    @staticmethod
    def _row_worker(z):
        return RayTracer.current.render_row(z)

    def render_parallel(self):
        RayTracer.current = self
        image = np.zeros((self.height, self.width, 3))
        with mp.get_context('fork').Pool(6) as p:
            for z, row in p.imap_unordered(RayTracer._row_worker, range(self.height)):
                image[z] = row

        self.image = image
        return image

    

    
#%%        
#Different orientation of spin
#Normalization #Set some tolerance #Normalization dont effect the trajectory. Only affects the transform of lambda to time?
#Light in the photon sphere diverges in our solution becuase of numerical uncertainty

if __name__ ==  "__main__":
    M = 1
    spacetime = SchwarzschildMetric(M=M)
    disk = AccretionDisk(4.2*M, 30*M)



    H = 600
    W = 1040           
    fov = np.radians(30)
    f=1
    pixel_size = 2*f*np.tan(fov/2) /W

    raytracer = RayTracer(spacetime = spacetime,
                        img_shape=(H, W), 
                        pixel_size=pixel_size,
                        background='black.jpg',
                        theta_cam=np.radians(85),
                        disk = disk)



    image = raytracer.render_parallel()

    plt.imshow(image)
    plt.axis('off')
    plt.savefig('bh_disk_test3_img600_1040.png', dpi = 300, bbox_inches = 'tight', pad_inches = 0)


