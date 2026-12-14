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

/**
 * Thrown when Deep Netts can't do what was asked, for example when a
 * network is built with invalid settings.
 *
 * <p>It is unchecked, like {@link IllegalArgumentException}.
 *
 * @since 4.0.0
 */
public class DeepNettsException extends RuntimeException {

    /**
     * Creates an exception without a message.
     */
    public DeepNettsException() {
    }

    /**
     * Creates an exception with a message.
     *
     * @param msg the message
     */
    public DeepNettsException(String msg) {
        super(msg);
    }

    /**
     * Creates an exception with a message and a cause.
     *
     * @param message the message
     * @param cause the exception that caused this one
     */
    public DeepNettsException(String message, Throwable cause) {
        super(message, cause);
    }

    /**
     * Creates an exception with a cause; the message is the cause's.
     *
     * @param cause the exception that caused this one
     */
    public DeepNettsException(Throwable cause) {
        super(cause);
    }
    
    
    
    
    
}
