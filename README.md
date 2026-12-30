# PlayingWithWarp
Fun with Warp, nothing serious

Dependencies:
Python (I used 3.12.3)
Warp
NumPy
pygame(For pygame files)
matplotlib (For non-pygame files)

What each file does:

main.py:
This is the tutorial code that was on the nvidia/warp repo, it's a good file to run to ensure both Warp
and NumPy are working properly.
You should get a NP array printed at the end as long as its working. 

galactic_dance.py:
I asked GPT-6.1 Terra to make something cool with warp. I gave it no further instructions and this is what it came up with.
Somewhat laggy when running on a 3060 though it does work well, likely would run better on a machine with a better GPU/more VRAM.

galactic_dance_pygame.py
Runs the same simulation in pygame, which is much smoother since matplotlib takes too much time to draw out every particle.

three_body.py
Three body problem simulation using matplotlib

three_body_pygame.py
Three body problem simulation using pygame, much quicker, also has settings to reset the simulations with different parameters.