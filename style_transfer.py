import tensorflow_hub as hub
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os
import time

hub_model = hub.load('https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2')

class NeuralStyleTransfer:
    def __init__(self, content_path, style_path, output_dir="output", content_weight=1e4, style_weight=1e-2):
        self.content_path = content_path
        self.style_path = style_path
        self.output_dir = output_dir
        self.content_weight = content_weight
        self.style_weight = style_weight

        os.makedirs(self.output_dir, exist_ok=True)

        # Load the VGG19 model
        self.vgg = self.load_vgg_model()
        self.content_layers = ['block5_conv2']
        self.style_layers = [
            'block1_conv1',
            'block2_conv1',
            'block3_conv1',
            'block4_conv1',
            'block5_conv1'
        ]

        self.num_content_layers = len(self.content_layers)
        self.num_style_layers = len(self.style_layers)

    # Utility function to load and process an image
    def load_img(self, path_to_img):
        max_dim = 512
        img = tf.io.read_file(path_to_img)
        img = tf.image.decode_image(img, channels=3)
        img = tf.image.convert_image_dtype(img, tf.float32)

        shape = tf.cast(tf.shape(img)[:-1], tf.float32)
        long_dim = max(shape)
        scale = max_dim / long_dim

        new_shape = tf.cast(shape * scale, tf.int32)
        img = tf.image.resize(img, new_shape)
        img = img[tf.newaxis, :]
        return img

    def tensor_to_image(self, tensor):
        tensor = tensor * 255
        tensor = np.array(tensor, dtype=np.uint8)
        if np.ndim(tensor) > 3:
            tensor = tensor[0]
        return PIL.Image.fromarray(tensor)

    def load_vgg_model(self):
        vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
        vgg.trainable = False
        return vgg

    def vgg_layers(self, layer_names):
        outputs = [self.vgg.get_layer(name).output for name in layer_names]
        model = tf.keras.Model([self.vgg.input], outputs)
        return model

    def gram_matrix(self, input_tensor):
        result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
        input_shape = tf.shape(input_tensor)
        num_locations = tf.cast(input_shape[1] * input_shape[2], tf.float32)
        return result / num_locations

    def get_feature_representations(self):
        content_image = self.load_img(self.content_path)
        style_image = self.load_img(self.style_path)

        style_extractor = self.vgg_layers(self.style_layers)
        content_extractor = self.vgg_layers(self.content_layers)

        style_outputs = style_extractor(style_image * 255)
        content_outputs = content_extractor(content_image * 255)

        style_features = [self.gram_matrix(style_output) for style_output in style_outputs]
        content_features = [content_output for content_output in content_outputs]

        return style_features, content_features, content_image, style_image

    def compute_loss(self, outputs, style_features, content_features):
        style_outputs = outputs['style']
        content_outputs = outputs['content']

        style_loss = tf.add_n([
            tf.reduce_mean((style_outputs[name] - style_features[i]) ** 2)
            for i, name in enumerate(self.style_layers)
        ])
        style_loss *= self.style_weight / self.num_style_layers

        content_loss = tf.add_n([
            tf.reduce_mean((content_outputs[name] - content_features[i]) ** 2)
            for i, name in enumerate(self.content_layers)
        ])
        content_loss *= self.content_weight / self.num_content_layers

        loss = style_loss + content_loss
        return loss

    def style_content_model(self):
        vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
        vgg.trainable = False

        outputs = [vgg.get_layer(name).output for name in (self.style_layers + self.content_layers)]
        model = tf.keras.Model([vgg.input], outputs)

        def forward_pass(inputs):
            inputs = inputs * 255.0
            preprocessed = tf.keras.applications.vgg19.preprocess_input(inputs)
            outputs = model(preprocessed)
            style_outputs, content_outputs = (outputs[:len(self.style_layers)],
                                              outputs[len(self.style_layers):])

            style_outputs = [self.gram_matrix(style_output) for style_output in style_outputs]

            content_dict = {name: value for name, value in zip(self.content_layers, content_outputs)}
            style_dict = {name: value for name, value in zip(self.style_layers, style_outputs)}

            return {'content': content_dict, 'style': style_dict}

        return forward_pass

    def run_style_transfer(self, epochs=10, steps_per_epoch=100):
        style_features, content_features, content_image, style_image = self.get_feature_representations()
        extractor = self.style_content_model()

        image = tf.Variable(content_image)
        opt = tf.optimizers.Adam(learning_rate=0.02)

        @tf.function()
        def train_step(image):
            with tf.GradientTape() as tape:
                outputs = extractor(image)
                loss = self.compute_loss(outputs, style_features, content_features)
            grad = tape.gradient(loss, image)
            opt.apply_gradients([(grad, image)])
            image.assign(tf.clip_by_value(image, 0.0, 1.0))
            return loss

        start = time.time()
        step = 0
        for n in range(epochs):
            for m in range(steps_per_epoch):
                step += 1
                loss = train_step(image)
                print(f"Epoch {n+1}, Step {m+1}/{steps_per_epoch}, Loss: {loss.numpy():.4f}")
            result = self.tensor_to_image(image)
            result.save(os.path.join(self.output_dir, f"stylized_epoch_{n+1}.jpg"))

        end = time.time()
        print(f"Total time: {end - start:.1f} seconds")
        return image

class StyleTransfer:
    def __init__(self, styles_dir='styles'):
        self.styles_dir = styles_dir
        self.available_styles = {
            'van_gogh': 'van_gogh.jpg',
            'monet': 'monet.jpg', 
            'picasso': 'picasso.jpg',
            'starry_night': 'starry_night.jpg',
            'the_scream': 'the_scream.jpg',
            'wave': 'wave.jpg',
            'udnie': 'udnie.jpg'
        }
    
    def load_image(self, image_path, max_dim=512):
        """Load and preprocess an image"""
        if isinstance(image_path, str):
            img = tf.io.read_file(image_path)
            img = tf.image.decode_image(img, channels=3)
        else:
            # If it's a file object
            img = tf.image.decode_image(image_path.read(), channels=3)
        
        img = tf.image.convert_image_dtype(img, tf.float32)
        
        shape = tf.cast(tf.shape(img)[:-1], tf.float32)
        max_dim = max_dim
        scale = max_dim / tf.reduce_max(shape)
        
        new_shape = tf.cast(shape * scale, tf.int32)
        img = tf.image.resize(img, new_shape)
        img = img[tf.newaxis, :]
        return img
    
    def apply_style(self, content_image, style_name):
        """Apply style transfer to content image"""
        # Get style image path
        style_filename = self.available_styles.get(style_name)
        if not style_filename:
            raise ValueError(f"Style {style_name} not found. Available styles: {list(self.available_styles.keys())}")
        
        style_path = os.path.join(self.styles_dir, style_filename)
        
        # Load images
        content_img = self.load_image(content_image)
        style_img = self.load_image(style_path)
        
        # Apply style transfer
        stylized_image = hub_model(tf.constant(content_img), tf.constant(style_img))[0]
        
        # Convert to PIL Image
        result = tf.squeeze(stylized_image)
        result = tf.image.convert_image_dtype(result, tf.uint8)
        result_np = result.numpy()
        
        return Image.fromarray(result_np)

# Initialize style transfer model
style_model = StyleTransfer()