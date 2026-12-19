# Monocular Depth Models: Depth Perception or Deception?

## Problem statement

A subfield of computer vision is monocular depth perception: predicting the depth of objects using only one image.

One drawback of these models is that they can be tricked by illusions such as forced perspective, where an object's depth can be manipulated to create false sizes.

Through my project, I want to answer the question of whether a model's output stays robust to visual tricks and, if not, what is happening in its internals. I'm interested in this because it's a nice intersection between computer vision and interpretability.

## Dataset

To carry out this experiment, I needed a dataset of images with cues consistent with their depth and images that contained inconsistent cues. One example of a consistent cue would be images where smaller object size (relative to the camera) indicated that the object was farther away, and vice versa. An inconsistent cue would be the opposite, where the smaller object is actually closer to the camera.

Unsurprisingly, a dataset such as this was difficult to find, especially one that came with depth maps for all the images. Instead, I decided to create a synthetic dataset using a small ray tracer built in NumPy, which allowed me to directly control the distance of each object from the rendering camera. From this, I was able to extract both an RGB image of what the scene looked like from the camera's perspective and an associated depth map for each image.

I decided to generate two different experiment setups:

- **Pedestal setup**, where each ball is supported by a stick pedestal.
- **Platform setup**, where each ball is supported by a stick pedestal as well as a platform block.

In both, the floor is lined with a chessboard pattern to give additional depth information.

For each setup, I had three sets of images:

- **Cue consistent**, where the smaller ball is farther away from the camera.
- **Cue inconsistent, same size**, where one ball is behind the other in depth but both look to be the same size.
- **Cue inconsistent, different size**, where the smaller ball is closer to the camera.

In total, I generated 670 images across the six categories:

| | Cue consistent | Inconsistent, same size | Inconsistent, different size |
|---|---|---|---|
| Pedestal | 159 | 88 | 88 |
| Platform | 159 | 88 | 88 |

I generated more of the cue-consistent images because they are the only set the main linear probe is trained on (explained further in the Algorithms section).

Additionally, I am using a monocular depth model called Marigold for this experiment. Marigold is built on the diffusion architecture. This means that it creates its depth output by taking the RGB input image and noise generated from a Gaussian distribution, and using the RGB image to denoise it into the final depth map.

I chose Marigold because most depth models are built on a pure transformer architecture, and I wanted to see whether the diffusion architecture was also susceptible to visual tricks.

## Algorithms

Since I wanted to understand how deep each layer of the model "sees" an object to be, a linear probe was the natural choice. It is a supervised linear regression model trained on each layer's activations.

For each ball, I average the layer's activations over that ball's pixels, and the probe predicts the ball's true distance in metres. To ask which ball is closer, I run the probe on each ball and pick the smaller predicted distance.

For each layer, I trained two linear probes. The main probe is the one used more extensively in the experiments, and the control probe is a baseline to check whether the model's internals even retain true depth information.

I trained the main probe only on the cue-consistent dataset, where size and true depth agree. Then I tested it on conflict images, where they disagree, to see whether each layer follows size or true depth.

I trained the control probe on the same scenes, but split into the three sets of images mentioned in the previous section. This means size is no longer a reliable cue, so I can test whether the layers retain other depth information.

I trained both probes on both scene setups.

## Results and visuals

### Final output of Marigold

As expected, Marigold's depth map is tricked. Below are the accuracy rates for the order of the balls in each of the three sets of images:

- Cue consistent: 100%
- Cue inconsistent, same size: 98%
- Cue inconsistent, different sizes: 26%

For the two setups:

- Pedestal: 4%
- Platform: 49%

![Marigold's depth map for a pedestal scene where the farther ball looks bigger, and how often its depth map gets the order right](results/slides/2_marigold_is_fooled.png)

### Main probe results

Unsurprisingly, the main probe was right 99–100% of the time at every layer on consistent images.

On the cue-inconsistent, different-size set, layers 1–10 had about 0–1% accuracy. This means the probe was almost always wrong, choosing the larger ball as closer, which implies that these layers followed the size cue. It stayed mostly wrong through layer 22, with accuracy peaking at around 29%, still much lower than the 50% baseline expected if the model were guessing at random. However, at layer 23, the first attention layer of the decoder, accuracy jumped from 4% to 78% and peaked at 90% at layer 26. After that, it fell again, ending at 54% at the final layer.

On the cue-inconsistent, same-size set, layers 1–11 had accuracy from 43% to 58%. This implies that the model may have been guessing randomly, since size was no longer a reliable cue. Then accuracy shot up to 75% at layer 12 and increased steadily to 100% from layer 23 onward.

![Main probe accuracy at each of Marigold's 39 U-Net layers, for the three sets of images](results/slides/3_layer_by_layer.png)

For the two experiment setups, accuracy was around 0% in layers 1–15 for both. Then both started rising at layer 23, and both peaked at layer 26. However, after the peak, pedestal accuracy dropped to around 26% by the final layer, while platform accuracy decreased less, to 81%.

This matches Marigold's final depth map, where the pedestal scenes have lower accuracy.

![Main probe accuracy on the different-size set at each layer, for pedestal and platform scenes](results/slides/4_scene_types.png)

### Control probe results

In layers 1–11, the accuracy was around 57–64%, close to the 50% baseline. From layer 12 onward, accuracy rose from 81% to 94–100% across most of the decoder, ending at 98% at the final layer.

![Control probe accuracy at each layer, all three sets of images together](results/slides/5_control_probe.png)

## Implications

Even though Marigold's final output may be incorrect, this does not mean that its internals lack the true depth information. This is evident from the accuracy of the final output on the cue-inconsistent, different-size set, which was far lower than the probe results for those scenes. In the early layers, apparent size is the stronger signal, and in pedestal scenes the last layers drift back toward the illusion. The results from the scenes with inconsistent cues but the same size suggest that when size is no longer a reliable cue, Marigold uses different cues. My guess is that Marigold starts to use the positions of the pedestals and platforms on the grid floor to predict depth.

## Limitations

Marigold, like most other monocular depth models, is trained mostly on real imagery and on depth maps captured by specialized depth cameras. My experiment's scene setups are very likely ones Marigold has never been trained on. Therefore, a major limitation of this project is the unrealistic data source.

Additionally, linear probes do not check whether Marigold actually uses the output of any particular layer in its final output. One potential future direction is to extract the vector representation of depth for each layer and use it as a steering vector. We could scale the vector at each layer, keeping all other layers constant, and check whether the change affects the magnitude of the final output.

## Reproducing the results

To reproduce the results, install the dependencies (Python 3.13), then run one command from the top folder of the repository. It renders the images, downloads Marigold, runs the probes and draws every figure in `results/`:

```
pip install -r requirements.txt
bash reproduce.sh
```

How to obtain the data, and what each data file holds, is described in [data/README.md](data/README.md).
