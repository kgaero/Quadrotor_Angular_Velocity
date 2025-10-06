"""
An interactive 3D simulation of a quadrotor's rotational dynamics.

This script demonstrates the relationship between body angular velocity,
spatial angular velocity, and the orientation of a rigid body (a quadrotor).
Users can interactively set the body angular velocity components (omega_b)
using sliders and observe the resulting motion in a 3D plot.

Key concepts illustrated:
- Rsb: The rotation matrix from the body frame {b} to the spatial frame {s}.
- omega_b: The angular velocity of the quadrotor expressed in its own body frame.
- omega_s: The same angular velocity expressed in the fixed spatial frame.
- Rsb_dot = Rsb @ skew(omega_b): The time derivative of the rotation matrix.

Dependencies:
- numpy
- matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider

def skew_symmetric(v):
    """
    Creates a skew-symmetric matrix from a 3-element vector.
    This is used for cross-product operations.
    """
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

# Quadrotor class to hold the state and dynamics
class Quadrotor:
    def __init__(self):
        # Initial rotation matrix (identity, body frame aligned with spatial frame)
        self.R_sb = np.identity(3)
        # Body angular velocity (initialized to zero)
        self.omega_b = np.zeros(3)

    def update(self, dt):
        """
        Updates the quadrotor's orientation based on the body angular velocity.
        """
        # Calculate the time derivative of the rotation matrix
        R_dot = self.R_sb @ skew_symmetric(self.omega_b)
        # Update the rotation matrix using Euler integration
        self.R_sb += R_dot * dt
        # Re-orthogonalize the rotation matrix to prevent numerical drift
        q, r = np.linalg.qr(self.R_sb)
        self.R_sb = q

    @property
    def omega_s(self):
        """
        Calculates the spatial angular velocity from the body angular velocity.
        """
        return self.R_sb @ self.omega_b

# --- Visualization Functions ---

def setup_plot():
    """Sets up the 3D plot for visualization."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlim([-1.5, 1.5])
    ax.set_ylim([-1.5, 1.5])
    ax.set_zlim([-1.5, 1.5])
    ax.set_xlabel('X_s')
    ax.set_ylabel('Y_s')
    ax.set_zlabel('Z_s')
    ax.set_title('Quadrotor Angular Velocity Simulation')
    ax.view_init(elev=20., azim=-35)
    return fig, ax

def draw_frame(ax, R, label):
    """Draws a coordinate frame on the plot."""
    origin = np.zeros(3)
    colors = ['r', 'g', 'b']
    axis_labels = ['x', 'y', 'z']
    for i in range(3):
        axis = R[:, i]
        ax.quiver(origin[0], origin[1], origin[2], axis[0], axis[1], axis[2],
                  color=colors[i], length=1.0, arrow_length_ratio=0.1)
        ax.text(axis[0], axis[1], axis[2], f'${label}_{axis_labels[i]}$', color=colors[i])

def draw_quadrotor_body(ax, R):
    """Draws a simple representation of the quadrotor body."""
    # Define the rotor positions in the body frame
    d = 0.5  # distance from center to rotor
    rotor_points = np.array([
        [d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0]
    ])
    # Transform rotor points to the spatial frame
    rotor_points_s = (R @ rotor_points.T).T

    # Draw arms
    ax.plot([rotor_points_s[0, 0], rotor_points_s[1, 0]],
            [rotor_points_s[0, 1], rotor_points_s[1, 1]],
            [rotor_points_s[0, 2], rotor_points_s[1, 2]], 'k-')
    ax.plot([rotor_points_s[2, 0], rotor_points_s[3, 0]],
            [rotor_points_s[2, 1], rotor_points_s[3, 1]],
            [rotor_points_s[2, 2], rotor_points_s[3, 2]], 'k-')

def draw_vector(ax, vector, color, label):
    """Draws a vector on the plot."""
    ax.quiver(0, 0, 0, vector[0], vector[1], vector[2],
              color=color, length=np.linalg.norm(vector), arrow_length_ratio=0.2,
              label=label)

def main():
    quadrotor = Quadrotor()
    fig, ax = setup_plot()

    # --- Setup Sliders for Interactivity ---
    plt.subplots_adjust(left=0.25, bottom=0.25)
    ax_omega_x = plt.axes([0.25, 0.1, 0.65, 0.03])
    ax_omega_y = plt.axes([0.25, 0.15, 0.65, 0.03])
    ax_omega_z = plt.axes([0.25, 0.2, 0.65, 0.03])

    s_omega_x = Slider(ax_omega_x, 'Omega_b_x', -2.0, 2.0, valinit=0)
    s_omega_y = Slider(ax_omega_y, 'Omega_b_y', -2.0, 2.0, valinit=0)
    s_omega_z = Slider(ax_omega_z, 'Omega_b_z', -2.0, 2.0, valinit=0)

    def update_animation(frame):
        # Update angular velocity from sliders
        quadrotor.omega_b = np.array([s_omega_x.val, s_omega_y.val, s_omega_z.val])

        # Update quadrotor state
        dt = 0.05
        quadrotor.update(dt)

        # --- Redraw the scene ---
        ax.cla() # Clear previous frame
        ax.set_xlim([-1.5, 1.5]); ax.set_ylim([-1.5, 1.5]); ax.set_zlim([-1.5, 1.5])
        ax.set_xlabel('X_s'); ax.set_ylabel('Y_s'); ax.set_zlabel('Z_s')
        ax.set_title('Quadrotor Angular Velocity Simulation')

        # Draw spatial and body frames
        draw_frame(ax, np.identity(3), 's')
        draw_frame(ax, quadrotor.R_sb, 'b')

        # Draw quadrotor body
        draw_quadrotor_body(ax, quadrotor.R_sb)

        # Draw angular velocity vectors
        draw_vector(ax, quadrotor.omega_s, 'purple', r'$\omega_s$ (Spatial)')
        # To draw body velocity, we must first rotate it to the spatial frame for plotting
        omega_b_in_s_frame = quadrotor.R_sb @ quadrotor.omega_b
        draw_vector(ax, omega_b_in_s_frame, 'orange', r'$\omega_b$ (Body)')

        # --- Display Text Information ---
        text_str = (
            "Body Angular Velocity ($\\omega_b$):\n"
            f"  x: {quadrotor.omega_b[0]:.2f}\n"
            f"  y: {quadrotor.omega_b[1]:.2f}\n"
            f"  z: {quadrotor.omega_b[2]:.2f}\n\n"
            "Spatial Angular Velocity ($\\omega_s$):\n"
            f"  x: {quadrotor.omega_s[0]:.2f}\n"
            f"  y: {quadrotor.omega_s[1]:.2f}\n"
            f"  z: {quadrotor.omega_s[2]:.2f}"
        )
        # Position the text box in the upper left corner of the plot
        ax.text2D(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', fc='wheat', alpha=0.5))

        ax.legend()

    # Create and run the animation. `blit=False` is important for compatibility across different OS.
    ani = FuncAnimation(fig, update_animation, frames=None, interval=50, blit=False)
    plt.show()

if __name__ == '__main__':
    main()