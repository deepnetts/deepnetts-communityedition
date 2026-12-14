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

import java.io.Serializable;
import javax.visrec.ml.data.DataSet;
import deepnetts.tensor.TensorBase;
import deepnetts.data.MLDataItem;

/**
 * Maps values from a range you give, [min, max], to [0, 1] with
 * (x - min) / (max - min). The same range is used for every column, for
 * inputs and for targets.
 *
 * <pre>{@code
 * new RangeScaler(0, 255).apply(dataSet); // pixel values to [0, 1]
 * }</pre>
 *
 * @apiNote The targets are scaled too: a target of 1 becomes 1/255 in the
 *          example above.
 * @since 4.0.0
 */
public class RangeScaler extends AbstractScaler {
    /**
     * The smallest value of the range.
     *
     * @serial
     */
    private final float min;
    /**
     * The largest value of the range.
     *
     * @serial
     */
    private final float max;
    /**
     * {@code max - min}.
     *
     * @serial
     */
    private final float range;
    
    /**
     * Creates a scaler for values in the given range.
     *
     * @param min the smallest value
     * @param max the largest value; must be greater than {@code min},
     *        otherwise the result is unspecified
     */
    public RangeScaler(float min, float max) {
        this.min = min;
        this.max = max;
        this.range = max - min;
    }
        
    /**
     * Scales the inputs and targets of every item, in place.
     *
     * @param dataSet the data set to scale
     */
    @Override
    public void apply(DataSet<MLDataItem> dataSet) {
        for (MLDataItem item : dataSet) {
            item.getInput().sub(min);
            item.getInput().div(range);
            item.getTargetOutput().sub(min);
            item.getTargetOutput().div(range);
        }
    }    
    
    /**
     * Scales the input, in place.
     *
     * @param input the input
     */
    public void scaleInput(TensorBase input) {
        input.sub(min);
        input.div(range);
    }
    
}
