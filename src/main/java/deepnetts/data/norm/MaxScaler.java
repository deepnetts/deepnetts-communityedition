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

package deepnetts.data.norm;

import deepnetts.tensor.TensorBase;
import deepnetts.tensor.Tensors;
import javax.visrec.ml.data.DataSet;
import deepnetts.data.MLDataItem;

/**
 * Divides each column by its largest absolute value, so that the values
 * are in [-1, 1], or in [0, 1] if none is negative. Scales inputs and
 * targets. Columns of zeros are left as they are.
 *
 * <pre>{@code
 * MaxScaler scaler = new MaxScaler(trainingSet);
 * scaler.apply(trainingSet);
 * // later: scale the input, predict, then undo the target scaling
 * scaler.scaleInput(input);
 * Tensor1D output = new Tensor1D(net.predict(input.getValues()));
 * scaler.deNormalizeOutputs(output);
 * }</pre>
 *
 * @since 4.0.0
 */
public final class MaxScaler extends AbstractScaler {
    /**
     * The largest absolute value of each input column (1 for a column of
     * zeros).
     *
     * @serial
     */
    private TensorBase maxInputs;
    /**
     * The largest absolute value of each target column (1 for a column of
     * zeros).
     *
     * @serial
     */
    private TensorBase maxOutputs;
                
    /**
     * Creates a scaler with the largest absolute values of the given data
     * set. The data set is not changed.
     *
     * @param dataSet the data set, not empty
     */
    public MaxScaler(DataSet<MLDataItem> dataSet) {
        // find max values for each component of input and output tensor/vector
        maxInputs = dataSet.get(0).getInput().copy();
        maxOutputs = dataSet.get(0).getTargetOutput().copy();
        
        // find max values for all components of input and output vectors
        for(MLDataItem item : dataSet) { // iterate all rows?
            maxInputs = Tensors.absMax(item.getInput(), maxInputs); // ako su nule pretvori ih u jedinicu Tensors.replace 
            maxInputs.replace(0, 1); // since ve dont want to divide with zero
            maxOutputs = Tensors.absMax(item.getTargetOutput(), maxOutputs);
            maxOutputs.replace(0, 1); // since ve dont want to divide with zero
        }        
    }
        
    /**
     * Divides the inputs and targets of every item by the column maximums, in
     * place.
     *
     * @param dataSet the data set to scale
     */
    @Override
    public void apply(DataSet<MLDataItem> dataSet) {
        // todo: prevent/catch division by zero - if something is zero then everything is zero
        for(MLDataItem item : dataSet) {
            item.getInput().div(maxInputs);
            item.getTargetOutput().div(maxOutputs); 
        }    
    }
    
    /**
     * Divides the input by the input maximums, in place.
     *
     * @param input the input
     */
    @Override
    public void scaleInput(TensorBase input) {
        input.div(maxInputs);
    }    

    /**
     * Returns the input maximums.
     *
     * @return the stored tensor (not a copy)
     */
    public TensorBase getMaxInputs() {
        return maxInputs;
    }

    /**
     * Sets the input maximums.
     *
     * @param maxInputs one value per input column, none 0
     */
    public void setMaxInputs(TensorBase maxInputs) {
        this.maxInputs = maxInputs;
    }

    /**
     * Returns the target maximums.
     *
     * @return the stored tensor (not a copy)
     */
    public TensorBase getMaxOutputs() {
        return maxOutputs;
    }

    /**
     * Sets the target maximums.
     *
     * @param maxOutputs one value per target column, none 0
     */
    public void setMaxOutputs(TensorBase maxOutputs) {
        this.maxOutputs = maxOutputs;
    }
           
    /**
     * Undoes the scaling of a network output, in place: multiplies it by the
     * target maximums.
     *
     * @param outputs the output, for example from {@code predict}
     */
    public void deNormalizeOutputs(final TensorBase outputs) {
        outputs.multiplyElementWise(maxOutputs);
    }
    
    /**
     * Undoes the scaling of an input, in place: multiplies it by the input
     * maximums.
     *
     * @param inputs the scaled input
     */
    public void deNormalizeInputs(final TensorBase inputs) {
        inputs.multiplyElementWise(maxInputs);
    }    
    
    /**
     * Same as {@link #scaleInput(TensorBase)}.
     *
     * @param input the input
     */
    public void normalizeInput(TensorBase input) {
        input.div(maxInputs);
    }    
   
}