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
import java.io.Serializable;
import javax.visrec.ml.data.DataSet;
import deepnetts.data.MLDataItem;

/**
 * Scales each column with (x - min) / (max - min), which maps
 * non-negative values to [0, 1]. Scales inputs and targets.
 *
 * <pre>{@code
 * MinMaxScaler scaler = DataSets.scaleToMinMax(trainingSet);
 * }</pre>
 *
 * @implNote Min and max are the values with the smallest and largest
 *           absolute value, so columns with negative values are not
 *           mapped to [0, 1]: -10, 0, 10 become -1, 0, 1. A column with
 *           a single value becomes {@code NaN}.
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#min-max-scaling">Glossary: min-max scaling</a>
 * @since 4.0.0
 */
public class MinMaxScaler extends AbstractScaler {
    /**
     * The minimum of each input column.
     *
     * @serial
     */
    private TensorBase minInput;
    /**
     * The maximum of each input column.
     *
     * @serial
     */
    private TensorBase maxInput;
    /**
     * The minimum of each target column.
     *
     * @serial
     */
    private TensorBase minOutput;   // ovo ne bi trebalo na outputs da se primenjuje???
    /**
     * The maximum of each target column.
     *
     * @serial
     */
    private TensorBase maxOutput;   
    /**
     * Max minus min, for each input column.
     *
     * @serial
     */
    private final TensorBase inDivider;
    /**
     * Max minus min, for each target column.
     *
     * @serial
     */
    private final TensorBase outDivider;
    
    /**
     * Creates a scaler with the minimums and maximums of the given data set.
     * The data set is not changed.
     *
     * @param dataSet the data set, not empty
     */
    public MinMaxScaler(DataSet<MLDataItem> dataSet) {
        // find min and max values for each component of input and output tensor/vector
        minInput = dataSet.get(0).getInput().copy();
        maxInput = dataSet.get(0).getInput().copy();
        minOutput = dataSet.get(0).getTargetOutput().copy();
        maxOutput = dataSet.get(0).getTargetOutput().copy();
        
        for(MLDataItem item : dataSet) {
            minInput = Tensors.absMin(item.getInput(), minInput);
            maxInput = Tensors.absMax(item.getInput(), maxInput);
            minOutput = Tensors.absMin(item.getTargetOutput(), minOutput);
            maxOutput = Tensors.absMax(item.getTargetOutput(), maxOutput);
        }      
        
        inDivider = maxInput.copy();
        inDivider.sub(minInput); // max-min for inputs
        outDivider = maxOutput.copy();
        outDivider.sub(minOutput); // max - min for outputs        
    }
        
    /**
     * Scales the inputs and targets of every item, in place.
     *
     * @param dataSet the data set to scale
     */
    @Override
    public void apply(DataSet<MLDataItem> dataSet) {
        for (MLDataItem item : dataSet) {
            item.getInput().sub(minInput);
            item.getInput().div(inDivider);
            item.getTargetOutput().sub(minOutput);
            item.getTargetOutput().div(outDivider);
        }
    }
    
    /**
     * Scales the input, in place.
     *
     * @param input the input
     */
    @Override
    public void scaleInput(TensorBase input) {
        input.sub(minInput);
        input.div(inDivider);
    }
}
