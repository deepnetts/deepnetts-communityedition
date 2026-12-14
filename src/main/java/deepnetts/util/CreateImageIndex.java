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

import java.io.IOException;

/**
 * Developer script: writes {@code index.txt} for an image folder with
 * {@link ImageSetUtils#createImageIndex}.
 *
 * @apiNote A developer script: its folders are fixed in the code, so it
 *          only runs on the author's machine. Use it as an example.
 * @since 4.0.0
 */
public class CreateImageIndex {
    /**
     * Runs the script.
     *
     * @param args not used
     * @throws IOException if a file can't be read or written
     */
    public static void main(String[] args) throws IOException {
       //ImageSetUtils.createImageIndex("D:\\datasets\\mnist\\train");
       ImageSetUtils.createImageIndex("D:\\datasets\\ut-zap50k-images-square");
       //ImageSetUtils.createImageIndex("D:\\datasets\\clouds\\swimcat");
    //   ImageSetUtils.createImageIndex("D:\\datasets\\CERTH_ImageBlurDataset\\TrainingSet256");
    }
}
