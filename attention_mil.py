"""
Attention-based Multiple Instance Learning for histopathology risk scoring.
Implements patient-level aggregation with learnable attention weights.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
import numpy as np
import logging
from typing import List

logger = logging.getLogger(__name__)

class AttentionMIL(layers.Layer):
    """Attention mechanism for Multiple Instance Learning."""

    def __init__(self, attention_dim: int = 128, **kwargs):
        super(AttentionMIL, self).__init__(**kwargs)
        self.attention_dim = attention_dim
        self.attention_weights = None

    def build(self, input_shape):
        # input_shape: (batch_size, num_patches, embedding_dim)
        self.attention_dense = layers.Dense(self.attention_dim, activation='tanh',
                                          kernel_regularizer=regularizers.l2(1e-4))
        self.attention_score = layers.Dense(1, activation=None,
                                          kernel_regularizer=regularizers.l2(1e-4))
        super(AttentionMIL, self).build(input_shape)

    def call(self, inputs):
        # inputs: (batch_size, num_patches, embedding_dim)

        # Compute attention scores
        attention_features = self.attention_dense(inputs)  # (batch_size, num_patches, attention_dim)
        attention_scores_raw = self.attention_score(attention_features)  # (batch_size, num_patches, 1)
        attention_scores = tf.nn.softmax(attention_scores_raw, axis=1)

        # Store attention scores for visualization
        self.attention_weights = attention_scores

        # Weighted sum of patch embeddings
        weighted_sum = tf.reduce_sum(inputs * attention_scores, axis=1)  # (batch_size, embedding_dim)

        return weighted_sum

    def get_attention_weights(self):
        """Get attention weights for visualization."""
        return self.attention_weights

    def get_config(self):
        config = super().get_config()
        config.update({
            'attention_dim': self.attention_dim,
        })
        return config


def create_attention_mil_model(embedding_dim: int = 2048,
                              hidden_dims: List[int] = [512, 256],
                              attention_dim: int = 64,
                              dropout_rate: float = 0.3,
                              num_classes: int = 3,
                              task_mode: str = 'classification') -> tf.keras.Model:
    """
    Create Attention-based MIL model for risk scoring.

    Args:
        embedding_dim: Input embedding dimension
        hidden_dims: Hidden layer dimensions
        attention_dim: Attention mechanism dimension
        dropout_rate: Dropout rate
        num_classes: Number of classes for classification
        task_mode: 'classification' or 'regression'

    Returns:
        Compiled Keras model
    """
    # Input: variable number of patches per patient
    inputs = layers.Input(shape=(None, embedding_dim), name='patch_embeddings')

    # Attention pooling
    attention_layer = AttentionMIL(attention_dim=attention_dim)
    patient_embedding = attention_layer(inputs)

    # Dense layers
    x = patient_embedding
    for hidden_dim in hidden_dims:
        x = layers.Dense(hidden_dim, activation='relu',
                        kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout_rate)(x)

    # Output layer
    if task_mode == 'classification':
        outputs = layers.Dense(num_classes, activation='softmax', name='risk_class')(x)
        loss = 'categorical_crossentropy'
        metrics = ['accuracy']
    else:  # regression
        outputs = layers.Dense(1, activation='sigmoid', name='risk_score')(x)
        loss = 'mse'
        metrics = ['mae']

    # Create model
    model = models.Model(inputs=inputs, outputs=outputs, name='AttentionMIL')

    # Compile
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)

    logger.info(f"Created Attention MIL model with {model.count_params()} parameters")
    logger.info(f"Task mode: {task_mode}, Loss: {loss}")

    return model


def create_attention_mil_with_transformer(embedding_dim: int = 2048,
                                        attention_dim: int = 128,
                                        num_heads: int = 8,
                                        num_layers: int = 2,
                                        ff_dim: int = 512,
                                        dropout_rate: float = 0.1,
                                        num_classes: int = 3,
                                        task_mode: str = 'classification') -> tf.keras.Model:
    """
    Create Attention MIL with Transformer encoder.

    Args:
        embedding_dim: Input embedding dimension
        attention_dim: Attention dimension
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        ff_dim: Feed-forward dimension
        dropout_rate: Dropout rate
        num_classes: Number of classes
        task_mode: Task mode

    Returns:
        Compiled model
    """
    # Input
    inputs = layers.Input(shape=(None, embedding_dim), name='patch_embeddings')

    # Positional encoding (simplified)
    positions = tf.range(start=0, limit=tf.shape(inputs)[1], delta=1)
    pos_encoding = layers.Embedding(input_dim=1000, output_dim=embedding_dim)(positions)
    pos_encoding = tf.expand_dims(pos_encoding, axis=0)
    pos_encoding = tf.cast(pos_encoding, inputs.dtype)
    x = inputs + pos_encoding

    # Transformer layers
    for _ in range(num_layers):
        # Multi-head attention
        attn_output = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embedding_dim)(x, x)
        attn_output = layers.Dropout(dropout_rate)(attn_output)
        attn_output = tf.cast(attn_output, x.dtype)
        x = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)

        # Feed-forward
        ffn_output = layers.Dense(ff_dim, activation='relu')(x)
        ffn_output = layers.Dense(embedding_dim)(ffn_output)
        ffn_output = layers.Dropout(dropout_rate)(ffn_output)
        ffn_output = tf.cast(ffn_output, x.dtype)
        x = layers.LayerNormalization(epsilon=1e-6)(x + ffn_output)

    # Attention pooling
    attention_dense = layers.Dense(attention_dim, activation='tanh')(x)
    attention_scores_raw = layers.Dense(1, activation=None)(attention_dense)
    attention_scores = tf.nn.softmax(attention_scores_raw, axis=1)
    patient_embedding = tf.reduce_sum(x * attention_scores, axis=1)

    # Classification head
    x = layers.Dense(256, activation='relu')(patient_embedding)
    x = layers.Dropout(dropout_rate)(x)

    if task_mode == 'classification':
        outputs = layers.Dense(num_classes, activation='softmax', name='risk_class')(x)
        loss = 'categorical_crossentropy'
    else:
        outputs = layers.Dense(1, activation='sigmoid', name='risk_score')(x)
        loss = 'mse'

    model = models.Model(inputs=inputs, outputs=outputs, name='TransformerMIL')

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'] if task_mode == 'classification' else ['mae'])

    logger.info(f"Created Transformer MIL model with {model.count_params()} parameters")

    return model


def extract_attention_weights(model: tf.keras.Model, inputs: np.ndarray) -> np.ndarray:
    """
    Extract attention weights from trained MIL model.

    Args:
        model: Trained MIL model
        inputs: Input patch embeddings

    Returns:
        Attention weights array
    """
    # Get the attention layer
    attention_layer = None
    for layer in model.layers:
        if isinstance(layer, AttentionMIL):
            attention_layer = layer
            break

    if attention_layer is None:
        logger.warning("No AttentionMIL layer found")
        return None

    # Forward pass to compute attention
    _ = model.predict(inputs, verbose=0)

    # Get attention weights
    attention_weights = attention_layer.get_attention_weights()
    return attention_weights.numpy() if attention_weights is not None else None