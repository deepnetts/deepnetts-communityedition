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

import deepnetts.tensor.Tensors;
import java.io.Serializable;
import javax.visrec.ml.data.DataSet;
import deepnetts.tensor.TensorBase;
import deepnetts.data.MLDataItem;

/**
 * Meant to divide each column by the power of 10 that brings its values
 * into [-1, 1], for example 500 by 1000. Scales inputs and targets.
 *
 * @implNote Not working yet: the divisors are taken from the last item
 *           only, and the power of 10 is often too small (500 is divided
 *           by 100). Use another scaler.
 * @since 4.0.0
 */
public class DecimalScaler extends AbstractScaler {
    /**
     * The divisor of each input column.
     *
     * @serial
     */
    private float[] inputDivisor;
    /**
     * The divisor of each target column.
     *
     * @serial
     */
    private float[] outputDivisor;
                
    /**
     * Creates a scaler for the given data set. The data set is not changed.
     *
     * @param dataSet the data set, not empty
     */
    public DecimalScaler(DataSet<MLDataItem> dataSet) {
        // find max values for each component of input and output tensor/vector
        inputDivisor = dataSet.get(0).getInput().copy().getValues();
        outputDivisor = dataSet.get(0).getTargetOutput().copy().getValues();
        
        // nadji maksimume za sve kolone
        for(MLDataItem item : dataSet) {
            inputDivisor = Tensors.absMax(item.getInput().getValues(), inputDivisor);
            outputDivisor = Tensors.absMax(item.getTargetOutput().getValues(), outputDivisor);
        }   
        
        // onda za svaki vektor nadji decimalnu skalu, 1, 10, 100, 1000 while (x>1) { x = x / 10.0f; scale++;}        
        for(MLDataItem item : dataSet) { 
            // i za svaku komponentu ulaznog ili izlaznog vektora
            inputDivisor = getDecimalScaleFor(item.getInput().getValues());
            outputDivisor = getDecimalScaleFor(item.getTargetOutput().getValues());        
        }
                
    }
    
      private float[] getDecimalScaleFor(float[] values) {
          float[] decimalScales = new float[values.length];
          
          for(int i=0; i<values.length; i++) {
              decimalScales[i] = getDecimalScaleFor(values[i]);
          }
          
          return decimalScales;
      }
    
    private float getDecimalScaleFor(float val) {
        float scale = 1;
        val = Math.abs(val);
        
         while (val>1) {
             scale = scale * 10;
             val = val / scale; 
         }         
        return scale; 
    }
        
    /**
     * Divides the inputs and targets of every item by the divisors, in place.
     *
     * @param dataSet the data set to scale
     */
    @Override
    public void apply(DataSet<MLDataItem> dataSet) {
        for(MLDataItem item : dataSet) {
            item.getInput().div(inputDivisor);
            item.getTargetOutput().div(outputDivisor);
        }    
    }
    
    /**
     * Divides the input by the input divisors, in place.
     *
     * @param input the input
     */
    public void scaleInput(TensorBase input) {
        input.div(inputDivisor);
    }    
       
}
