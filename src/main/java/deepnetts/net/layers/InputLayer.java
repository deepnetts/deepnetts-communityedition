/**
 *  DeepNetts is pure Java Deep Learning Library with support for Backpropagation
 *  based learning and image recognition.
 *
 *  Copyright (C) 2017  Zoran Sevarac <sevarac@gmail.com>
 *
 * This file is part of DeepNetts.
 *
 * DeepNetts is free software: you can redistribute it and/or modify it under
 * the terms of the GNU General Public License as published by the Free Software
 * Foundation, either version 3 of the License, or (at your option) any later
 * version.
 *
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
 * Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with
 * this program. If not, see <https://www.gnu.org/licenses/>.package
 * deepnetts.core;
 */
package deepnetts.net.layers;

import deepnetts.core.DeepNetts;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.Tensor4D;
import deepnetts.tensor.TensorBase;

/**
 * The first layer of every network: it holds the input and passes it, as
 * it is, to the next layer. It has no weights and does no computation.
 *
 * <p>The constructor sets the shape of the input:
 *
 * <table class="striped">
 *   <caption>Input shapes</caption>
 *   <thead>
 *     <tr><th scope="col">Constructor</th><th scope="col">Input tensor</th>
 *         <th scope="col">Typical use</th></tr>
 *   </thead>
 *   <tbody>
 *     <tr><th scope="row">{@code (width)}</th>
 *         <td>{@code Tensor1D(width)}</td><td>one sample of numbers</td></tr>
 *     <tr><th scope="row">{@code (width, batchSize)}</th>
 *         <td>{@code Tensor2D(width, batchSize)}</td>
 *         <td>a batch, one column per sample</td></tr>
 *     <tr><th scope="row">{@code (depth, width, height)}</th>
 *         <td>{@code Tensor3D(depth, height, width)}</td>
 *         <td>one image</td></tr>
 *     <tr><th scope="row">{@code (batchSize, depth, width, height)}</th>
 *         <td>{@code Tensor4D(batchSize, depth, width, height)}</td>
 *         <td>a batch of images</td></tr>
 *   </tbody>
 * </table>
 *
 * @implNote In the 4D case the initial tensor has {@code width} rows and
 * {@code height} columns, the opposite of the 3D case. This only matters
 * for non-square images, and only until {@link #setInput(TensorBase)}
 * replaces the tensor, which network methods such as {@code predict} do.
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#input-layer">Input layer (glossary)</a>
 * @since 4.0.0
 */
public class InputLayer extends AbstractLayer {
    // TODO: add batch size as first dim in tensor

    private static final long serialVersionUID = 6519195289402298178L;
    /**
     * The number of dimensions of the input tensor, from 1 to 4.
     *
     * @serial
     */
    private int tensorDim = 0;

    /**
     * Creates an input layer for one image.
     *
     * @param depth the number of channels, such as 3 for an RGB image
     * @param width the width of the image (number of columns)
     * @param height the height of the image (number of rows)
     */
    public InputLayer(int depth, int width, int height) {
        super(ActivationType.LINEAR);
        this.width = width;
        this.height = height;
        this.depth = depth;  // number of input channels / depth
        this.tensorDim = 3;
        init();
    }

    /**
     * Creates an input layer for a batch of images. See the implementation note
     * in the class description.
     *
     * @param batchSize the number of images in a batch
     * @param depth the number of channels, such as 3 for an RGB image
     * @param width the width of each image
     * @param height the height of each image
     */
    public InputLayer(int batchSize, int depth, int width, int height) {
        super(ActivationType.LINEAR);
        this.width = width;
        this.height = height;
        this.depth = depth;  // number of input channels / depth
        this.batchSize = batchSize;
        this.tensorDim = 4;
        init();
    }

    /**
     * Creates an input layer for a batch of samples, each a list of
     * {@code width} numbers. The input is a {@code Tensor2D} with one column
     * per sample.
     *
     * @param width the number of inputs per sample
     * @param batchSize the number of samples in a batch
     */
    public InputLayer(int width, int batchSize) {
        super(ActivationType.LINEAR);
        this.width = width;
        this.height = 1;
        this.batchSize = batchSize;
        this.depth = 1; // using single input channel
        this.tensorDim = 2;
        init();
    }

    /**
     * Creates an input layer for a batch of samples. If {@code isGPU} is
     * {@code false}, this is the same as {@link #InputLayer(int, int)}. If it
     * is {@code true}, the input is a {@code Tensor4D} with shape
     * {@code (batchSize, 1, width, 1)}.
     *
     * @param width the number of inputs per sample
     * @param batchSize the number of samples in a batch
     * @param isGPU whether to use the 4D layout
     */
    public InputLayer(int width, int batchSize, boolean isGPU) { // height je batch size za single dim layers
        super(ActivationType.LINEAR);
        this.width = width;
        this.height = 1;
        this.batchSize = batchSize;
        this.depth = 1; // using single input channel
        if (!isGPU) {
            this.tensorDim = 2;
        } else {
            this.tensorDim = 4;
        }
        init();
    }

    /**
     * Creates an input layer for one sample: a list of {@code width} numbers.
     *
     * @param width the number of inputs
     */
    public InputLayer(int width) { // @fix: treba da bude size i height da ide na size
        super(ActivationType.LINEAR);
        this.width = width;
        this.height = 1;
        this.depth = 1;
        this.tensorDim = 1;
        init();
    }

    /**
     * Creates an input tensor of zeros with the shape set by the constructor.
     * The outputs are the same tensor. The constructors call this method.
     */
    @Override
    public final void init() { // ovaj metod je sad nepotreban kad setInput setuje tensor - potreban je zbog inicijalizacije
        if (tensorDim == 1) {
            inputs = new Tensor1D(width);
        } else if (tensorDim == 2) {
            inputs = new Tensor2D(width, batchSize);
        } else if (tensorDim == 3) {
            inputs = new Tensor3D(depth, height, width);
        } else if (tensorDim == 4) {
            inputs = new Tensor4D(batchSize, depth, width, height);
        }
        outputs = inputs;  // in input layer outputs are pointing to the same tensor as inputs        
    }

    /**
     * Sets the input of the network. The tensor is used as it is, not copied,
     * and becomes the outputs of this layer.
     *
     * <p>The shape must match this layer; otherwise the result is unspecified.
     * It is not checked.
     *
     * @param in the input
     */
    public void setInput(TensorBase in) {
        // TODO: check input tensor dimensions and throw exception if they dont match: 1d, 2d, 3d
//        if (height == 1 && depth == 1) {
//            inputs = new Tensor1D(width);
//        } else {
//            inputs = new Tensor3D(depth, height, width);
//        }

        this.inputs = in;
        this.outputs = inputs;

    }

    /**
     * Not supported: the input layer does no computation. Networks skip this
     * layer in the forward pass.
     *
     * @throws IllegalStateException always
     */
    @Override
    public void forward() {
        throw new IllegalStateException("This method does nothing in this class and should never be called");
    }

    /**
     * Not supported: the input layer does no computation. Networks skip this
     * layer in the backward pass.
     *
     * @throws IllegalStateException always
     */
    @Override
    public void backward() {
        throw new IllegalStateException("This method does nothing in this class and should never be called");
    }

    /**
     * Does nothing: the input layer has no weights.
     */
    @Override
    public void applyWeightChanges() {
    }

    /**
     * Returns a description of this layer, such as
     * {@code Input Layer { width:28, height:28, depth:1 }}.
     * 
     * @return a description of this layer
     */
    @Override
    public String toString() {
        if (height == 1 && depth == 1) {
            return "Input Layer { width:" + width + ", height:" + height + ", depth:" + depth + " }";
        } else {
            return "Input Layer { width:" + width + ", height:" + height + ", depth:" + depth + " }";
        }
    }

    /**
     * Returns the number of dimensions of the input tensor.
     * 
     * @return a number from 1 to 4
     */
    public int getTensorDim() {
        return tensorDim;
    }

}
