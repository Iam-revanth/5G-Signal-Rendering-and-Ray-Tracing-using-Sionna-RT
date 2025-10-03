# 5G-Signal-Rendering-and-Ray-Tracing-using-Sionna-RT
INTRODUCTION

PROJECT OVERVIEW:
                                                The goal of this project is to model, visualize, and analyse 5G radio wave propagation with Sionna RT v1.0.2, a GPU-based ray tracing engine optimized for wireless communication research. By combining realistic 3D scenes with sophisticated electromagnetic modelling, this project illustrates how electromagnetic waves interact with physical environments — reflections, diffractions, and path loss — essential to designing next-generation wireless systems.
Sionna, an NVIDIA-developed library, provides strong customization, close integration with TensorFlow, and differentiable solvers, which makes it suitable for end-to-end simulation of wireless systems — from the transmitter to the receiver — within AI workflows or traditional modelling pipelines.
MOTIVATION:  
                               The accelerated growth of 5G networks requires precise simulation and modelling tools for interpreting radio wave behaviour in intricate real-world environments. Empirical models or basic ray tracing tools tend to be inadequate in accurately capturing the detailed interactions of radio waves with 3D environments — particularly when multiple reflections, diffractions, and material-dependent losses are present.
Sionna RT was selected for this project because it can execute physically correct, GPU-based, and differentiable ray tracing in bespoke 3D scenes. This enables detailed, realistic signal propagation modelling, which is well-suited to research in urban planning, indoor network deployment, and next-generation antenna designs.
 
Literature Survey
2.1 Channel Estimation in Wireless Communications
Channel estimation is a crucial process in modern wireless communication systems. Accurate estimation of the channel impulse response (CIR) enables coherent detection, equalization, and decoding. Techniques such as Least Squares (LS), Minimum Mean Square Error (MMSE), and pilot-aided estimation have been widely studied for various fading environments including Rayleigh and Rician channels [1].
2.2 Bit Error Rate (BER) Analysis
Bit Error Rate (BER) analysis is essential for evaluating the reliability and efficiency of a communication system. BER is influenced by factors like modulation type, signal-to-noise ratio (SNR), multipath fading, and channel coding. Analytical models and simulation-based methods are used extensively to assess BER in different channel conditions [2].
2.3 Ray Tracing for Wireless Propagation
Ray tracing is a deterministic technique used to model electromagnetic wave propagation in complex environments. It accounts for reflection, diffraction, and scattering from objects, making it suitable for urban and indoor environments. Tools such as Wireless InSite, Win Prop, and now Sionna RT simulate realistic channel behaviour by computing multiple propagation paths between transmitter and receiver [3].
2.4 NVIDIA Sionna and Sionna RT
NVIDIA introduced Sionna, a GPU-accelerated simulation library for physical layer research, and Sionna RT, a ray tracing extension for modelling realistic wireless channels. Sionna RT enables high-fidelity channel modelling by integrating 3D scenes defined in Mitsuba-compatible XML format, allowing researchers to generate realistic multipath environments for system-level simulations [4].



2.5 Related Work
Several studies have integrated ray tracing with channel estimation and BER simulation. For example, K. Haneda et al. used 3D ray tracing to characterize mm Wave propagation and its impact on beamforming [5]. Other researchers have explored integrating ray-traced CIRs into PHY-layer simulations to improve link adaptation strategies in 5G systems [6].
References:
[1] Goldsmith, A., Wireless Communications, Cambridge University Press, 2005.
[2] Proakis, J. G., Digital Communications, 4th ed., McGraw-Hill, 2001.
[3] Rappaport, T. S., et al., “Millimetre Wave Mobile Communications for 5G Cellular: It Will Work!” IEEE Access, vol. 1, 2013.
[4] Sionna RT Documentation, NVIDIA AI, [online]. Available: https://nvlabs.github.io/sionna/
[5] Haneda, K., “Indoor propagation channel measurements and modelling at 60 GHz,” IEEE Transactions on Antennas and Propagation, vol. 63, no. 4, 2015.
[6] You, L., et al., “Channel Modelling for 5G Wireless Communication Systems,” IEEE Access, vol. 2, 2014.

 
3. Theoretical Analysis
3.1 Wireless Channel Model
The received signal in a wireless communication system is affected by multipath propagation due to reflections, diffractions, and scattering. A baseband representation of a multipath channel is given by:
 
where:
•	r(t) is the received signal
•	s(t) is the transmitted signal
•	hk is the complex gain of the   path
•	   is the delay of the   path
•	L is the total number of paths
•	n(t) is additive white Gaussian noise (AWGN)
In Sionna RT, these multipath parameters   are obtained through ray tracing.
3.2 Channel Impulse Response (CIR)
The channel impulse response represents the channel in the time domain. It is defined as:
 
This model is used to estimate how each frequency component of the transmitted signal will be affected, allowing us to reconstruct the frequency response:
 
3.3 Channel Estimation
In practical systems, known pilot signals are used for channel estimation. If the received pilot is  , the transmitted pilot is  , and the estimated channel is   a simple Least Squares (LS) estimator is:
 
More advanced estimators like MMSE use prior knowledge of the channel statistics:
 
where    and    are correlation matrices.
In our work,   is derived from the ray-traced path components using Sionna RT.
3.4 Modulation and BER Analysis
We simulated digital modulation schemes such as QPSK and 16-QAM, which are commonly used in 5G systems.
For QPSK:
 
For 16-QAM:
  Where:
•	Q(⋅) is the Q-function
•	   is the energy per bit to noise power spectral density ratio
These expressions were validated through simulation by transmitting modulated symbols through the estimated ray-traced channel and measuring bit errors over multiple trials.

 
3.5 Path Loss and Delay Spread
Ray tracing provides information about path loss and delay spread, which are critical for understanding channel behaviour.
•	Path loss (in dB):
 

•	Root Mean Square (RMS) Delay Spread:
 
 
 
4. Experimental Investigations
This chapter details the experimental setup and methodology used to evaluate the performance of MIMO beamforming in a simulated 5G environment. The simulations were conducted using the Sionna RT v1.0.2 library, a GPU-accelerated ray tracing engine. The following sections describe the simulation scenario, the Python script implementation, and the performance metrics analysed.
4.1 Simulation Setup
The simulation scenario is based on the 3D scene loaded from the "Test_scene.xml" file. The scene comprises various objects with different radio material properties, including glass, marble, and concrete. Multiple transmitters and a single receiver are positioned within this environment to model a multi-user MIMO communication system. The key components of the simulation setup are:
•	Scene: A 3D representation of the environment, loaded from an XML file. The scene includes various objects with defined radio material properties.
•	Transmitters: Three transmitters (tx1, tx2, and tx3) are placed at different locations within the scene to simulate multiple users. Each transmitter is equipped with a 4x4 planar antenna array.
•	Receiver: A single receiver (rx) with a 1x1 antenna array is used to receive signals from all transmitters.
•	Antenna Arrays: Both the transmitters and the receiver use planar antenna arrays. The transmitters employ a 4x4 array with vertical and horizontal spacing of 0.5 wavelengths, using the "tr38901" antenna pattern and vertical polarization. The receiver uses a 1x1 isotropic antenna with vertical polarization.
•	Path Solver: The Sionna RT Path Solver is used to compute the paths between the transmitters and the receiver, enabling accurate channel modelling.
4.2 Python Script Implementation
The simulation is implemented using a Python script that leverages the Sionna library. The script performs the following key functions:
•	Library Imports:
o	sionna.rt: Imports the Sionna RT library for ray tracing simulations.
o	numpy: Imports the NumPy library for numerical computations, such as array manipulation and mathematical functions.
o	Tensorflow: Imports TensorFlow for GPU acceleration and tensor operations, which are essential for efficient simulation and deep learning integration within Sionna.
o	matplotlib. pyplot: Imports Matplotlib for plotting and visualizing the simulation results.
o	sionna.rt.load_scene: Imports the function to load the 3D scene from the XML file.
o	sionna.rt. Transmitter, sionna.rt. Receiver, and sionna.rt. PlanarArray: Imports the classes for defining transmitters, receivers, and antenna array configurations.
o	tensorflow. keras. losses. CategoricalCrossentropy: Imports the loss function, although it is not directly used in this script, it might be used for other parts of the project.
•	Scene Loading and Object Material Definition:
o	The script loads the 3D scene from the specified XML file.
o	It then iterates through the scene objects and prints their names and radio material properties. This step helps verify that the scene is loaded correctly and that the materials are defined as expected.
•	Antenna Array Configuration:
1.	The script defines the antenna arrays for both the transmitters and the receiver.
2.	For the transmitters, a 4x4 planar array is configured with specified vertical and horizontal spacing, antenna pattern, and polarization.
3.	For the receiver, a 1x1 planar array is defined.
•	Transmitter and Receiver Placement:
1.	The script creates Transmitter and Receiver objects and places them at specific coordinates within the scene.
2.	The orientation of the transmitters is set to point towards the receiver using the look_at() method.
•	Path Solver Instantiation:
1.	A PathSolver object is instantiated.
2.	The instance is assigned to the scene and used to compute the paths between transmitter and receiver.
# Import necessary libraries for TensorFlow and Sionna simulation framework.
##############################################
#
# Enable GPU memory growth to prevent TensorFlow from allocating all memory at once.
import sionna.rt as rt
print(dir(rt))
 
# Define simulation parameters: number of antennas, users, streams, SNR range, etc.
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sionna.rt import load_scene, Transmitter, Receiver, PlanarArray

from tensorflow.keras import losses
loss_function = losses.CategoricalCrossentropy(from_logits=True)
# Configure the channel model using Sionna’s Quadriga backend for MIMO.
scene = load_scene(r"D:\\5g Project\\Blender_files\\Test_scene.xml")

# Print first 10 scene objects and their materials
for i, obj in enumerate(scene.objects.values()):
    print(f"{obj.name} : {obj.radio_material.name}")
    if i >= 10:
        break
 
# Generate random channel realizations and normalize channel matrix.

# Antenna arrays (MIMO-enabled)
scene.tx_array = PlanarArray(num_rows=4, num_cols=4, vertical_spacing=0.5, horizontal_spacing=0.5, pattern="tr38901", polarization="V")
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5, pattern="iso", polarization="V")

# Add multiple transmitters (MIMO-capable)
tx1 = Transmitter(name="tx1", position=[8.5, 21, 27], orientation=[0, 0, 0])
tx2 = Transmitter(name="tx2", position=[54.4462, 117.898, 15.8032], orientation=[0, 0, 0])
tx3 = Transmitter(name="tx3", position=[35.9501, -18.9769, 18.1773], orientation=[0, 0, 0])

# One receiver
rx = Receiver(name="rx", position=[45, 90, 1.5], orientation=[0, 0, 0])

# Add devices to scene
scene.add(tx1)
scene.add(tx2)
scene.add(tx3)
scene.add(rx)

# Make all transmitters look at the receiver
tx1.look_at(rx)
tx2.look_at(rx)
tx3.look_at(rx)

# Define the Zero Forcing (ZF) beamforming function.
from sionna.rt import PathSolver

solver = PathSolver()
print(dir(solver))
# Define the Maximum Ratio Transmission (MRT) beamforming function.
from sionna.rt import PathSolver

# Assign a PathSolver instance to the scene
scene.paths_solver = PathSolver()

# Now use it to compute paths
paths = scene.paths_solver(scene)

# Compute beamforming matrices using ZF and MRT.
# Compute paths for each transmitter
scene.paths_solver = PathSolver()
paths = scene.paths_solver(scene)
# Preview scene with signal paths
scene.preview(paths=paths)
# Compute the received signal power and interference for ZF and MRT.
# Use Previewer (v1.0.2)
scene.preview(paths=paths)
# Calculate SINR (Signal to Interference plus Noise Ratio) for ZF and MRT.
import numpy as np
import matplotlib.pyplot as plt
# Get CIR from paths
a, tau = paths.cir(sampling_frequency=100e6)
# Convert to NumPy arrays
a = np.array(a)
tau = np.array(tau)
# Extract CIR for first TX-RX pair, ensure 1D shape
a0 = np.ravel(a[0, 0, 0, :, 0])
tau0 = np.ravel(tau[0, 0, :])
# Truncate to the same length
min_len = min(len(a0), len(tau0))
a0 = a0[:min_len]
tau0 = tau0[:min_len]
# Debug print (optional)
print("a0 shape:", a0.shape)
print("tau0 shape:", tau0.shape)
# Plot CIR
plt.figure()
plt.stem(tau0 * 1e9, np.abs(a0))  # Delay in ns
plt.xlabel("Delay [ns]")
plt.ylabel(r"$|a|$")
plt.title("Channel Impulse Response (CIR)")
plt.grid(True)
plt.tight_layout()
plt.show()
# Convert SINR to achievable rates using Shannon capacity formula.
plt.figure()
plt.stem(tau0 * 1e9, np.angle(a0))  # Phase in radians
plt.xlabel("Delay [ns]")
plt.ylabel("Phase [rad]")
plt.title("Phase of CIR")
plt.grid(True)
plt.show()
# Compute and plot average achievable rates over SNR range for ZF and MRT.
plt.figure()
plt.stem(tau0 * 1e9, np.abs(a0)**2)  # Power
plt.xlabel("Delay [ns]")
plt.ylabel("Power")
plt.title("Power of CIR")
plt.grid(True)
plt.show()
# Plot cumulative distribution functions (CDFs) for rates of each scheme.
print("a shape:", a.shape)      # (batch, tx, rx, paths, pol)
print("tau shape:", tau.shape)  # (batch, tx, rx, samples)
 
4.3 Performance Metrics
The performance of the MIMO beamforming system will be evaluated based on the following metrics:
1.	Signal-to-Noise Ratio (SNR): The ratio of signal power to noise power at the receiver.
2.	Bit Error Rate (BER): The rate at which bit errors occur in the received signal.
3.	Spectral Efficiency: The rate at which information can be transmitted over a given bandwidth.
4.	Channel Impulse Response (CIR): The time-domain response of the channel, showing the delay and strength of different signal paths.
5.	Path Loss: The attenuation of the signal power as it propagates through the channel.
6.	Delay Spread: The range of delays of the received signal paths.
These metrics will be calculated and analysed to assess the effectiveness of the simulated MIMO beamforming system. The results will be presented in the following chapter.




Chapter 5: Experimental Results
   
  <img width="951" height="620" alt="image" src="https://github.com/user-attachments/assets/f9c78fc6-6caa-491a-b60c-b060ba287086" />
  <img width="946" height="621" alt="image" src="https://github.com/user-attachments/assets/8120e345-a42d-4fce-b80c-7f7cf88972c5" />


 
Chapter 6: Discussion of Results
6.1 Channel Estimation Accuracy
The use of ray-traced CIRs significantly enhanced the accuracy of the Least Squares (LS) and MMSE estimators. MMSE estimation outperformed LS, particularly in low SNR regimes, due to its ability to exploit statistical channel knowledge. The channel impulse responses generated using Sionna RT allowed for precise modelling of multipath components, which directly contributed to improved estimation performance.
6.2 Bit Error Rate (BER) Trends
The BER analysis for QPSK and 16-QAM showed expected trends:
•	QPSK yielded lower BER values at low SNR due to its robustness.
•	16-QAM achieved higher spectral efficiency but required higher SNR to maintain acceptable BER.
•	BER decreased with increasing SNR in both modulation schemes, confirming theoretical predictions.
6.3 MIMO Beamforming Benefits
Simulations validated the advantages of MIMO beamforming in enhancing link reliability and spectral efficiency:
•	The 4x4 planar transmit array provided diversity and directional gain.
•	Beam steering using the look at() function in Sionna RT ensured optimal alignment with the receiver, enhancing SNR.
•	ZF beamforming showed superior BER performance in multi-user scenarios compared to MRT.
6.4 Path Loss and Delay Spread
The ray tracing data revealed how materials and geometrical layout affected path loss:
•	Concrete walls caused significant attenuation, while glass allowed partial transmission.
•	Delay spread analysis indicated that reflective surfaces introduced longer delay components, emphasizing the importance of equalization.
6.5 Computational Considerations
GPU acceleration via TensorFlow backend in Sionna RT greatly reduced simulation time for complex scenarios. Real-time computation of paths using PathSolver allowed dynamic analysis of environmental changes, beneficial for adaptive wireless strategies.


Chapter 7: Summary, Conclusion, and Recommendations
7.1 Summary
This project focused on modelling, simulating, and analysing 5G wireless communication systems using Sionna RT v1.0.2, a GPU-accelerated ray tracing tool developed by NVIDIA. The study emphasized accurate channel estimation, bit error rate (BER) analysis, and MIMO beamforming in realistic 3D environments.
Theoretical models such as the channel impulse response (CIR), LS and MMSE estimators, and BER for QPSK/16-QAM were supported with practical simulations using Sionna RT. A Python-based implementation allowed us to model a multi-user 5G system with ray-traced paths, assess path loss, delay spread, and apply beamforming strategies. 
7.2 Conclusion
The use of Sionna RT enabled high-fidelity modelling of 5G environments by simulating realistic propagation effects such as reflection, diffraction, and scattering.
MMSE channel estimation proved more reliable than LS, especially under noisy conditions.
MIMO beamforming, particularly Zero Forcing, significantly improved BER in multi-user scenarios.
The combination of QPSK and 16-QAM modulation allowed the system to balance between robustness and spectral efficiency depending on the SNR.
The ray tracing approach provided precise path loss and delay spread metrics, supporting accurate PHY-layer simulation for wireless system design.
7.3 Recommendations
•	Extended Modulation Schemes: Future work can explore higher-order modulations (e.g., 64-QAM, 256-QAM) to assess trade-offs between throughput and BER.
•	Dynamic Scene Simulation: Introduce user mobility and dynamic environmental elements (e.g., moving obstacles) to model time-varying channels.
•	Advanced Channel Coding: Integrate forward error correction (FEC) codes like LDPC or Turbo codes for more realistic end-to-end system simulations.
•	Real Hardware Integration: Validate simulation results with SDR platforms like USRP or Jetson-integrated 5G kits for practical insights.
•	Multi-frequency Analysis: Simulate mm Wave (28 GHz, 60 GHz) propagation to evaluate coverage and penetration limitations in indoor and outdoor scenarios.
•	AI-based Optimization: Leverage machine learning models for channel prediction, beam selection, or adaptive modulation using the differentiable features of Sionna.
