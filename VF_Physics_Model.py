import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
from matplotlib.patches import Rectangle

# --- 1. The Physics Class (Unchanged) ---
class VocalFoldModel:
    def __init__(self, m1, m2, k1, k2, b1, b2, kc, x0_1, x0_2):
        self.m1, self.m2 = m1, m2
        self.k1, self.k2 = k1, k2
        self.b1, self.b2 = b1, b2
        self.kc = kc
        self.x0_1, self.x0_2 = x0_1, x0_2

    def eq3_continuity(self, U, A):
        if A <= 1e-6: A = 1e-6 
        return U / A

    def eq4_bernoulli(self, P_lung, rho, v):
        P = P_lung - 0.5 * rho * (v**2)
        return P

    def eq1_body_dynamics(self, P_g1, v1, x1, x2):
        force_coupling = self.kc * (x1 - x2) # Corrected sign
        force_spring   = self.k1 * (x1 - self.x0_1)
        force_damper   = self.b1 * v1
        if x1 < 0: force_spring += 3 * self.k1 * x1 
        # Corrected sign (Subtract coupling)
        a1 = (P_g1 - force_damper - force_spring - force_coupling) / self.m1
        return a1

    def eq2_cover_dynamics(self, P_g2, v2, x1, x2):
        force_coupling = self.kc * (x2 - x1)
        force_spring   = self.k2 * (x2 - self.x0_2)
        force_damper   = self.b2 * v2
        if x2 < 0: force_spring += 3 * self.k2 * x2 
        # Corrected sign (Subtract coupling)
        a2 = (P_g2 - force_damper - force_spring - force_coupling) / self.m2
        return a2
    def get_derivatives(self, state, P_lung, rho_air, vf_length, u_flow):
        """
        Calculates the rates of change [v1, v2, a1, a2] for a given state [x1, x2, v1, v2].
        """
        x1, x2, v1, v2 = state
        
        # Geometry
        x_effective = max((x1 + x2) / 2.0, 0.0)
        Area = vf_length * 2 * x_effective
        
        # Aerodynamics
        v_air = self.eq3_continuity(u_flow, Area)
        Pressure = self.eq4_bernoulli(P_lung, rho_air, v_air)
        if x_effective <= 0: 
            Pressure = P_lung
            
        # Forces
        F1 = Pressure * vf_length * 0.003
        F2 = Pressure * vf_length * 0.002
        
        # Accelerations
        a1 = self.eq1_body_dynamics(F1, v1, x1, x2)
        a2 = self.eq2_cover_dynamics(F2, v2, x1, x2)
        
        return np.array([v1, v2, a1, a2])
    
    def explicit_euler_step(self, state, dt, P_lung, rho_air, vf_length, u_flow):
        """
        Executes one standard Explicit Euler integration step.
        Calculates all new states simultaneously based on the current state.
        """
        derivatives = self.get_derivatives(state, P_lung, rho_air, vf_length, u_flow)
        
        # y_{n+1} = y_n + dt * f(t_n, y_n)
        next_state = state + dt * derivatives
        
        return next_state

    def semi_implicit_euler_step(self, state, dt, P_lung, rho_air, vf_length, u_flow):
        """
        Executes one Semi-Implicit (Symplectic) Euler integration step.
        Updates velocity first, then uses new velocity to update position.
        This matches the exact logic of your original implementation.
        """
        x1, x2, v1, v2 = state
        
        # Get accelerations from the current state
        _, _, a1, a2 = self.get_derivatives(state, P_lung, rho_air, vf_length, u_flow)
        
        # 1. Update velocities using current accelerations
        v1_new = v1 + a1 * dt
        v2_new = v2 + a2 * dt
        
        # 2. Update positions using NEW velocities
        x1_new = x1 + v1_new * dt
        x2_new = x2 + v2_new * dt
        
        return np.array([x1_new, x2_new, v1_new, v2_new])

    def rk4_step(self, state, dt, P_lung, rho_air, vf_length, u_flow):
        """
        Executes one 4th-Order Runge-Kutta integration step.
        """
        k1 = self.get_derivatives(state, P_lung, rho_air, vf_length, u_flow)
        k2 = self.get_derivatives(state + 0.5 * dt * k1, P_lung, rho_air, vf_length, u_flow)
        k3 = self.get_derivatives(state + 0.5 * dt * k2, P_lung, rho_air, vf_length, u_flow)
        k4 = self.get_derivatives(state + dt * k3, P_lung, rho_air, vf_length, u_flow)
        
        # RK4 Weighted Average
        next_state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return next_state

# --- 2. Simulation Setup ---

if __name__ == "__main__":
    # Constants
    RHO_AIR = 1.2  
    P_LUNG  = 800  
    VF_LENGTH = 0.014 
    U_FLOW = 0.0002 

    # Time settings
    DT = 0.00002  
    STEPS = 2000  

    # Initialize Model
    vf = VocalFoldModel(
        m1=0.00015, m2=0.00005,   
        k1=40,      k2=10,        
        b1=0.005,   b2=0.002,     
        kc=20,                    
        x0_1=0.0005, x0_2=0.0005  
    )

    # Time settings
    DT = 0.00002  
    STEPS = 2000  

    # Initialize Model
    vf = VocalFoldModel(
        m1=0.00015, m2=0.00005,   
        k1=40,      k2=10,        
        b1=0.005,   b2=0.002,     
        kc=20,                    
        x0_1=0.0005, x0_2=0.0005  
    )

    # Storage
    x1_hist, x2_hist = [], []

    # Initial State Vector: [x1, x2, v1, v2]
    state = np.array([vf.x0_1, vf.x0_2, 0.0, 0.0])

    print("Calculating Physics...")
    for i in range(STEPS):
        # Store positions for the matplotlib animation (converting m to mm)
        x1_hist.append(state[0] * 1000) 
        x2_hist.append(state[1] * 1000)

        # Reconstructed Euler Call (Choose one):
        # state = vf.explicit_euler_step(state, DT, P_LUNG, RHO_AIR, VF_LENGTH, U_FLOW)
        state = vf.semi_implicit_euler_step(state, DT, P_LUNG, RHO_AIR, VF_LENGTH, U_FLOW)

    print("Physics Calculation Complete.")

    # --- 3. Animation Helper Functions (Visuals) ---

    def create_spring_path(x_start, y_start, x_end, y_end, coils=6, width=0.1):
        dx = x_end - x_start
        dy = y_end - y_start
        length = np.sqrt(dx**2 + dy**2)
        angle = np.arctan2(dy, dx)
        if length <= 0: return [(x_start, y_start)]

        x_local = np.linspace(0, length, coils * 2 + 2)
        y_local = np.zeros_like(x_local)
        y_local[1:-1:2] = width / 2
        y_local[2:-1:2] = -width / 2

        x_global = x_start + x_local * np.cos(angle) - y_local * np.sin(angle)
        y_global = y_start + x_local * np.sin(angle) + y_local * np.cos(angle)
        return list(zip(x_global, y_global))

    def create_damper_shapes(x_start, y_start, x_end, y_end, width=0.15):
        cyl_len = 0.4
        piston_len = 0.4
        cyl_x = [x_start, x_start + cyl_len, x_start + cyl_len, x_start]
        cyl_y = [y_start + width/2, y_start + width/2, y_start - width/2, y_start - width/2]
        rod_x = [x_end, x_end - piston_len]
        rod_y = [y_end, y_end]
        head_x = [x_end - piston_len, x_end - piston_len]
        head_y = [y_end - width/2 + 0.02, y_end + width/2 - 0.02]
        return (cyl_x, cyl_y), (rod_x, rod_y), (head_x, head_y)

    # --- 4. Animation Setup with Sliders ---

    # Adjust figure to make room for slider at bottom
    fig, ax = plt.subplots(figsize=(10, 7))
    plt.subplots_adjust(bottom=0.25) # Leave space at bottom

    # Wider View (Corrected per previous instruction)
    ax.set_xlim(-1, 3.5)  
    ax.set_ylim(0, 3.5)
    ax.set_aspect('equal')
    ax.set_title("Lumped-Element 2-Mass Model (Interactive)")
    ax.set_xlabel("Lateral Position (mm) [0 = Glottal Midline]")
    ax.set_ylabel("Vertical Position (Inferior -> Superior)")

    # Static Elements
    wall = Rectangle((-0.8, 0.5), 0.3, 2.5, color='#444444', label='Thyroid Cartilage')
    ax.add_patch(wall)

    # Dynamic Elements
    m1_rect = Rectangle((0, 0.5), 0.8, 1.0, color='#e57373', ec='black', label='m1 (Body)') 
    ax.add_patch(m1_rect)
    m1_text = ax.text(0, 0, "m1", ha='center', va='center', color='white', fontweight='bold')

    m2_rect = Rectangle((0, 1.6), 0.8, 1.0, color='#f06292', ec='black', label='m2 (Cover)')
    ax.add_patch(m2_rect)
    m2_text = ax.text(0, 0, "m2", ha='center', va='center', color='white', fontweight='bold')

    spring_k1, = ax.plot([], [], 'b-', lw=2, label='Springs')
    spring_k2, = ax.plot([], [], 'b-', lw=2)
    spring_kc, = ax.plot([], [], 'b-', lw=2)

    damper_b1_cyl, = ax.plot([], [], 'k-', lw=2)
    damper_b1_rod, = ax.plot([], [], 'k-', lw=1.5)
    damper_b1_head, = ax.plot([], [], 'k-', lw=3)

    damper_b2_cyl, = ax.plot([], [], 'k-', lw=2)
    damper_b2_rod, = ax.plot([], [], 'k-', lw=1.5)
    damper_b2_head, = ax.plot([], [], 'k-', lw=3)

    ax.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.axvline(0, color='k', linestyle=':', alpha=0.5, label='Midline')

    # --- 5. Slider & Button Control ---

    # Slider Axes
    ax_slider = plt.axes([0.2, 0.1, 0.65, 0.03], facecolor='lightgoldenrodyellow')
    time_slider = Slider(
        ax=ax_slider,
        label='Time (ms)',
        valmin=0,
        valmax=STEPS * DT * 1000, # Max time in ms
        valinit=0,
        valstep=DT*1000
    )

    # Play/Pause Button Axes
    ax_button = plt.axes([0.8, 0.025, 0.1, 0.04])
    play_button = Button(ax_button, 'Pause', hovercolor='0.975')

    # Global variables for animation control
    is_playing = True

    def update_frame(frame_idx):
        """Updates the visual elements for a specific frame index."""
        # Safety check
        if frame_idx >= len(x1_hist): frame_idx = len(x1_hist) - 1
        
        x1_curr = x1_hist[frame_idx]
        x2_curr = x2_hist[frame_idx]
        wall_face_x = -0.5
        width_m1 = 1.0
        width_m2 = 1.0

        # Masses
        m1_rect.set_x(x1_curr - width_m1)
        m1_text.set_position((x1_curr - width_m1/2, 1.0))
        m2_rect.set_x(x2_curr - width_m2)
        m2_text.set_position((x2_curr - width_m2/2, 2.1))

        # Springs
        k1_path = create_spring_path(wall_face_x, 1.0, x1_curr - width_m1, 1.0)
        spring_k1.set_data(*zip(*k1_path))
        k2_path = create_spring_path(wall_face_x, 2.1, x2_curr - width_m2, 2.1)
        spring_k2.set_data(*zip(*k2_path))
        kc_path = create_spring_path(x1_curr - width_m1/2, 1.5, x2_curr - width_m2/2, 1.6, coils=3, width=0.08)
        spring_kc.set_data(*zip(*kc_path))

        # Dampers
        cyl, rod, head = create_damper_shapes(wall_face_x, 0.7, x1_curr - width_m1, 0.7)
        damper_b1_cyl.set_data(cyl); damper_b1_rod.set_data(rod); damper_b1_head.set_data(head)
        
        cyl, rod, head = create_damper_shapes(wall_face_x, 1.8, x2_curr - width_m2, 1.8)
        damper_b2_cyl.set_data(cyl); damper_b2_rod.set_data(rod); damper_b2_head.set_data(head)

        return (m1_rect, m2_rect, spring_k1, spring_k2, spring_kc)

    def animate(frame):
        """Called by FuncAnimation."""
        global is_playing
        
        # Update slider to match animation (if playing)
        if is_playing:
            current_time_ms = frame * DT * 1000
            # Disconnect callback temporarily to avoid loop
            time_slider.eventson = False 
            time_slider.set_val(current_time_ms)
            time_slider.eventson = True
            return update_frame(frame)
        else:
            # If paused, do nothing (slider controls the frame)
            return (m1_rect,)

    def on_slider_change(val):
        """Called when slider is moved manually."""
        global is_playing
        # Convert time (ms) back to frame index
        frame_idx = int(val / (DT * 1000))
        update_frame(frame_idx)
        fig.canvas.draw_idle()

    def toggle_play(event):
        global is_playing
        if is_playing:
            ani.event_source.stop()
            play_button.label.set_text("Play")
            is_playing = False
        else:
            ani.event_source.start()
            play_button.label.set_text("Pause")
            is_playing = True

    # Connect Widgets
    time_slider.on_changed(on_slider_change)
    play_button.on_clicked(toggle_play)

    # Start Animation
    ani = animation.FuncAnimation(fig, animate, frames=len(x1_hist), interval=10, blit=False)

    plt.show()