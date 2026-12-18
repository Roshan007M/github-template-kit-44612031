# Prompt 05: Student-Friendly Technical Explainer

## Objective
Convert a technical concept into a structured explanation for learning and revision.

## Before
`Explain how a CNN works.`

## After
```text
ROLE: You are a patient computer science tutor.
TASK: Explain Convolutional Neural Networks (CNNs) to a second-year engineering student.
ASSUMED KNOWLEDGE: Basic Python and introductory machine learning; no prior deep-learning mathematics.
COVER:
1. What a CNN is and why it is used for images.
2. Convolution and filters.
3. Feature maps.
4. Pooling.
5. Fully connected layers and classification.
6. One simple image-classification example.
7. Advantages and limitations.
FORMAT:
- Start with a simple definition.
- Explain the pipeline in numbered steps.
- Include a text-based flow diagram.
- Define technical terms when first used.
- End with a recap and three revision questions.
CONSTRAINTS: Use accurate beginner-friendly language. Do not claim CNNs always outperform other models.
```

## Sample AI output
A Convolutional Neural Network (CNN) is a type of neural network commonly used to recognise patterns in images. It learns visual features such as edges, textures and shapes from training examples.

```text
Input image
    ↓
Convolution filters
    ↓
Feature maps
    ↓
Pooling
    ↓
More feature extraction
    ↓
Classification layer
    ↓
Predicted class
```

1. **Input image:** represented as numerical pixel values.
2. **Convolution:** learnable filters move across the image and respond to patterns.
3. **Feature map:** filter responses form maps that highlight detected patterns.
4. **Pooling:** feature maps may be reduced in size while retaining useful information.
5. **Classification:** later layers use extracted features to estimate the image class.

For example, a CNN trained with labelled cat and dog images can learn patterns to classify a new image. Performance depends on the data, model design, training and evaluation.

**Advantages:** CNNs can learn spatial features and share filter weights across image locations.  
**Limitations:** They may need substantial labelled data and compute, and can perform poorly when training data does not represent real inputs.

**Revision questions:** What does a convolution filter do? Why is pooling used? Name one limitation of CNNs.

## Self-evaluation
**9/10.** The prompt sets the learner's level, defines the concepts and requests a diagram and revision questions. A worked numerical example could improve it further.

## What improved
The revised prompt gives a clear teaching sequence and learning outcomes rather than requesting an undefined explanation.

## Verification
Check terminology against course notes or a recognised deep-learning textbook before using it in a formal submission.
