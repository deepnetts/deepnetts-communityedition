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

import java.util.HashMap;

/**
 * A set of {@link Parameter}s by name, with typed getters.
 *
 * @apiNote Nothing in the library uses this class. For hyperparameter
 *          search use {@link deepnetts.automl.Parameters}.
 * @since 4.0.0
 */
public class Parameters {
    HashMap<String, Parameter> parameters;

    /**
     * Creates an empty set.
     */
    public Parameters() {
        parameters = new HashMap<>();
    }
    
    /**
     * Returns the parameter with the given name.
     *
     * @param name the name
     * @return the parameter, or {@code null} if there is none
     */
    public Parameter<?> get(String name) {
        return parameters.get(name);
    }
    
    /**
     * Returns a {@code Float} value.
     *
     * @param name the name; the parameter must exist, otherwise the result is
     *        unspecified
     * @return the value
     * @throws ClassCastException if the value is not a {@code Float}
     */
    public Float getFloat(String name) {
        return  (Float) parameters.get(name).getValue();
    }    
    
    /**
     * Returns an {@code Integer} value.
     *
     * @param name the name; the parameter must exist, otherwise the result is
     *        unspecified
     * @return the value
     * @throws ClassCastException if the value is not an {@code Integer}
     */
    public Integer getInteger(String name) {
        return  (Integer) parameters.get(name).getValue();
    }    
    
    /**
     * Returns a {@code Boolean} value.
     *
     * @param name the name; the parameter must exist, otherwise the result is
     *        unspecified
     * @return the value
     * @throws ClassCastException if the value is not a {@code Boolean}
     */
    public Boolean getBoolean(String name) {
        return (Boolean) parameters.get(name).getValue();
    }
    
    /**
     * Returns a {@code String} value.
     *
     * @param name the name; the parameter must exist, otherwise the result is
     *        unspecified
     * @return the value
     * @throws ClassCastException if the value is not a {@code String}
     */
    public String getString(String name) {
        return (String) parameters.get(name).getValue();
    }    
       
    /**
     * Adds a parameter, replacing one with the same name.
     *
     * @param param the parameter
     */
    public void put(Parameter<?> param){
        parameters.put(param.getName(), param);
    }
    
    
    
}