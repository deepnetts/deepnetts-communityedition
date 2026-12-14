package deepnetts.util;

import java.io.IOException;

/**
 * Developer script: generates "negative" images (random shapes) for
 * the class "none of these".
 *
 * @apiNote A developer script: its folders are fixed in the code, so it
 *          only runs on the author's machine. Use it as an example.
 * @since 4.0.0
 */
public class GenerateRandomNegative {
    /**
     * Runs the script.
     *
     * @param args not used
     * @throws IOException if a file can't be read or written
     */
    public static void main(String[] args) throws IOException { 
     // ImageUtils.generateRandomColoredImages(64,64, 66, "D:/datasets/DukeSet/negative");
      //ImageUtils.generateRandomFilledRectImages(64,64, 20, "C:/Users/Zoran/Documents/DukeSet/negative");
      ImageUtils.generateRandomFilledCenteredRect(64,64, 20, "C:/Users/Zoran/Documents/DukeSet/negative");
     //ImageUtils.generateNoisyImage(64, 64, 30, "C:/Users/Zoran/Documents/DukeSet/negative"); // 
      //  ImageSetUtils.createImageIndex("D:\\datasets\\LegoPeopleNoviJecaPreprocessed\\");
    }
}
