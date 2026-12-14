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
import javax.visrec.ml.data.DataSet;
import deepnetts.data.MLDataItem;

/**
 * <a href="https://www.deepnetts.com/cookbook/glossary/#standardization">Standardizes</a> each input column:
 * subtracts its mean and divides by its standard deviation, so the column
 * has mean 0 and standard deviation 1. Targets are not changed.
 *
 * <pre>{@code
 * Standardizer scaler = new Standardizer(trainingSet);
 * scaler.apply(trainingSet);
 * scaler.apply(testSet);
 * }</pre>
 *
 * <p>The standard deviation is the sample one, divided by {@code n - 1}.
 *
 * @implNote A column with a single value has a standard deviation of 0
 *           and becomes {@code NaN}.
 * @since 4.0.0
 */
public class Standardizer extends AbstractScaler {
    // only appy to decimal inputs, not binary values
    /**
     * The mean of each input column.
     *
     * @serial
     */
    private final TensorBase mean;
    /**
     * The standard deviation of each input column.
     *
     * @serial
     */
    private final TensorBase std;
    
    
    /**
     * Creates a scaler with the means and standard deviations of the inputs
     * of the given data set. The data set is not changed.
     *
     * @param dataSet the data set, with at least two items
     */
    public Standardizer(DataSet<MLDataItem> dataSet) {
        TensorBase t = dataSet.get(0).getInput();
        mean = (TensorBase)t.clone(); // new TensorBase(t.size()); 
        mean.fill(0);
        std = (TensorBase)t.clone(); //new TensorBase(t.size());
        std.fill(0);
        
        for(MLDataItem item : dataSet) {
            mean.add(item.getInput());
        }         
        mean.div(dataSet.size());
                
        //std = sqrt(sum((x-m)^2)/(n-1));
        
        for(MLDataItem item : dataSet) {
            TensorBase diff = item.getInput().copy();
            diff.sub(mean);
            diff.multiplyElementWise(diff);  // ^2
            std.add(diff);            
        }        
        std.div(dataSet.size()-1);
        std.sqrt();           
    }
        
    /**
     * Standardizes the inputs of every item, in place.
     *
     * @param dataSet the data set to scale
     */
    @Override
    public void apply(DataSet<MLDataItem> dataSet) {
        for (MLDataItem item : dataSet) {
            item.getInput().sub(mean);
            item.getInput().div(std);
        }
    }
    
    /**
     * Standardizes the input, in place.
     *
     * @param input the input
     */
    @Override
    public void scaleInput(TensorBase input) {
        input.sub(mean);
        input.div(std);
    }    
    
}
