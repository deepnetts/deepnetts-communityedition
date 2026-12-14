/**  
 *  DeepNetts is pure Java Deep Learning Library with support for Backpropagation 
 *  based learning and image recognition.
 * 
 *  Copyright (C) 2017  Zoran Sevarac <sevarac@gmail.com>
 *
 *  This file is part of DeepNetts.
 *
 *  DeepNetts is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.package deepnetts.core;
 */
    
package deepnetts.util;

import java.util.Arrays;
import java.util.List;

/**
 * A named value.
 *
 * @param <T> the type of the value
 * @apiNote Nothing in the library uses this class or {@link Parameters}.
 *          For hyperparameter search use {@link deepnetts.automl.Parameter}.
 * @since 4.0.0
 */
public class Parameter<T> {
    String name;
    T value;


    /**
     * Creates a parameter.
     *
     * @param name the name
     * @param value the value
     */
    public Parameter(String name, T value) {
        this.value = value;
        this.name = name;
    }

    /**
     * Returns the name.
     *
     * @return the name
     */
    public String getName() {
        return name;
    }      
    
    /**
     * Returns the value.
     *
     * @return the value
     */
    public T getValue() {
        return value;
    }
    
    /**
     * Returns the parameters as a fixed-size list.
     *
     * @param a the parameters
     * @return the list
     */
    public static List<Parameter> listOf(Parameter ... a) {
        return Arrays.asList(a);
    }

    @Override
    public String toString() {
        return "Parameter{" + "name=" + name + ", value=" + value + '}';
    }

    
  
}
