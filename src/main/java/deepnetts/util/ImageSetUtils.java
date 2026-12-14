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

import deepnetts.data.ExampleImage;
import deepnetts.data.ImageSet;
import java.awt.image.BufferedImage;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileNotFoundException;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedList;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Random;
import java.util.logging.Logger;
import java.util.stream.Collectors;
import javax.imageio.ImageIO;

/**
 * Static helpers that prepare a folder of images for
 * {@link deepnetts.data.ImageSet}: index and label files, resizing,
 * renaming and class balancing.
 *
 * <p>The expected layout is one subfolder per class, named after the
 * class:
 * <pre>{@code
 * images/
 *   cat/  c1.jpg c2.jpg ...
 *   dog/  d1.jpg ...
 * }</pre>
 * {@code new ImageSet(width, height, "images")} calls
 * {@link #createLabelsIndex} and {@link #createImageIndex} itself when
 * the files are missing.
 *
 * @since 4.0.0
 */
public class ImageSetUtils {

    /**
     * Name of the labels file, {@code "labels.txt"}: one class label per
     * line.
     */
    public static final String LABELS_FILE = "labels.txt";
    /**
     * Name of a training index file, {@code "train.txt"}; not used.
     */
    public static final String TRAIN_FILE = "train.txt";
    /**
     * Name of a test index file, {@code "test.txt"}; not used.
     */
    public static final String TEST_FILE = "test.txt";
    /**
     * Name of the image index file, {@code "index.txt"}: one line per
     * image, the path followed by a space and the label.
     */
    public static final String IMAGE_IDX_FILE = "index.txt";

    private static final Logger LOGGER = Logger.getLogger(ImageSetUtils.class.getName());


  /**
   * Scales and center-crops every image to the target size, saves the
   * results as {@code label/label_n.ext} in the target folder, writes
   * {@code labels.txt} and {@code index.txt} there, and returns the images
   * as a data set.
   *
   * <p>Each image is scaled so its shorter side fits, then cut to size
   * around the center, the way ImageNet images are usually prepared.
   *
   * @param sourcePath the folder with one subfolder per class
   * @param targetPath the output folder; must exist
   * @param targetWidth the image width
   * @param targetHeight the image height
   * @param useAbsolutePaths {@code true} to write full paths to the index
   * @return the images, with their labels
   * @throws IOException if a file can't be read or written
   * @implNote With {@code useAbsolutePaths == false} the index lists the
   *           original file names, not the saved ones, so it can't be
   *           loaded. The labels file is not sorted and includes a
   *           {@code negative} folder, unlike {@link #createLabelsIndex}.
   */
  public static ImageSet createDataSetFromRawImages(String sourcePath, String targetPath, int targetWidth, int targetHeight, boolean useAbsolutePaths) throws IOException {
    ImageSet imageSet = new ImageSet(targetWidth, targetHeight);

    // list all subddirectories / categories
    List<String> labels = labelsFromSubDirectories(sourcePath);
    List<String> imgIndex = new ArrayList<>();

    for(final String label: labels) { // for all subdirectories (parallel stream)
        createdDirectory(new File(targetPath + File.separator + label));
        // load all images from target path into memory
        Map<File, BufferedImage> categoryImages = ImageUtils.loadFileImageMapFromDirectory((new File(sourcePath + File.separator + label))); // make sure we're loading only image files
        int count = 0;
        for(final Map.Entry<File, BufferedImage> entry : categoryImages.entrySet()) {
            // scale to smaller dimension and crop imagecenter

            final String fileName = entry.getKey().getName();

            LOGGER.info("Processing image " + fileName);
            count++;

            // scale image an add it to image set
            final BufferedImage scaledImage = ImageUtils.scaleBySmallerAndCrop(entry.getValue(), targetWidth, targetHeight);
            imageSet.add(new ExampleImage(scaledImage, label));

            // write scaled image to target dir
            final String imgType = ImageUtils.getImageType(entry.getKey());
            final String targetFile = targetPath + File.separator + label + File.separator + label+"_"+count+"."+imgType; // make sure the key is only filename without the path
            ImageIO.write(scaledImage, imgType, new File(targetFile)); // ovde pisi i png fajlocve aimenaim numerisi sa 123

            // and put it in image index (add labels to generated files too)
            if (useAbsolutePaths) {
                imgIndex.add(targetFile + " " + label);
            } else {
                imgIndex.add(label + File.separator + fileName + " " + label);
            }

            // create augmented images here?
            //

            LOGGER.info(targetFile + " done!");
        }
    }

    // create labels.txt
    writeToFile(labels, targetPath + File.separator +LABELS_FILE);

    // create index.txt
    writeToFile(imgIndex, targetPath + File.separator + IMAGE_IDX_FILE);

    return imageSet;
  }

  // ovo i prethodnu metodi najbolje na kraju staviti u neku klasu koja sve to radi, ili napraviti onaj pipeline
  /**
   * Saves {@code num} random crops of each image, as
   * {@code label/label_n_k.ext} in the destination folder. Uses the seed
   * 123, so the crops repeat from run to run.
   *
   * @param srcPath the folder with one subfolder per class
   * @param destPath the output folder; must exist
   * @param targetWidth the crop width; at most the image width
   * @param targetHeight the crop height; at most the image height
   * @param num the number of crops per image
   * @throws IOException if a file can't be read or written
   * @implNote Crops start at the top-left corner when the image is at most
   *           5 pixels larger than the crop.
   */
  public static void createRandomlyCroppedImages(String srcPath, String destPath, int targetWidth, int targetHeight, int num) throws IOException {
   List<String> labels = labelsFromSubDirectories(srcPath);
    List<String> imgIndex = new ArrayList<>();
    Random random = new Random(123);

    for(final String label: labels) { // for all subdirectories (parallel stream)
        createdDirectory(new File(destPath + File.separator + label));
        // load all images from target path into memory
        Map<File, BufferedImage> categoryImages = ImageUtils.loadFileImageMapFromDirectory((new File(srcPath + File.separator + label))); // make sure we're loading only image files
        int count = 0;
        for(final Map.Entry<File, BufferedImage> entry : categoryImages.entrySet()) {
            // scale to smaller dimension and crop imagecenter

            final String fileName = entry.getKey().getName();

            LOGGER.info("Processing image " + fileName);
            count++;

            // scale image an add it to image set
            List<BufferedImage> randomlyCropedImages = ImageUtils.randomCrop(entry.getValue(), targetWidth, targetHeight, num, random);
           // imageSet.add(new ExampleImage(scaledImage, label));

            // write scaled image to target dir
            final String imgType = ImageUtils.getImageType(entry.getKey());
            final String targetFile =  label + File.separator + label+"_"+count; // make sure the key is only filename without the path

            ImageUtils.writeImages(randomlyCropedImages, destPath, targetFile, imgType);


//ImageIO.write(scaledImage, imgType, new File(targetFile)); // ovde pisi i png fajlocve aimenaim numerisi sa 123

            // and put it in image index (add labels to generated files too)
//            if (useAbsolutePaths) {
//                imgIndex.add(targetFile + " " + label);
//            } else {
//                imgIndex.add(label + File.separator + fileName + " " + label);
//            }

            // create augmented images here?
            //

            LOGGER.info(targetFile + " done!");
        }
        // new index cn be created here with separate method
    }
  }

    private static void  createdDirectory(File dir) {
       if (!dir.exists()) dir.mkdir();
    }

  /**
   * Returns the names of the subfolders: the class labels.
   *
   * @param path the folder
   * @return the labels, in no particular order
   * @throws DeepNettsException if {@code path} is not a folder
   */
  public static List<String> labelsFromSubDirectories(String path) {
      // getLabelsFromSubdirectories
        List<String> labels = new ArrayList<>();
        File rootDir = new File(path);
        if (!rootDir.isDirectory()) throw new DeepNettsException("Specified path must be a directory: "+path);
        String[] subDirs = rootDir.list();

        for(String dir : subDirs){
            if (new File(path+"/"+dir).isDirectory()) {
                labels.add(dir);
            }
        }

        return labels;
    }

    /**
     * Writes the strings to a file, one per line.
     *
     * @param list the strings
     * @param fileName the file; overwritten if it exists
     * @throws IOException if the file can't be written
     */
    public static void writeToFile(List<String> list, String fileName) throws IOException {
        File file = new File(fileName);

        try (PrintWriter pw = new PrintWriter(new BufferedWriter(new FileWriter(file)))) {
            list.forEach((str) -> {
                pw.println(str);
            });
        }
    } 

    /**
     * Writes {@code labels.txt} in the folder: the subfolder names, sorted,
     * without {@code negative}.
     *
     * <p>A {@code negative} folder can hold images that belong to none of the
     * classes; their targets are all zeros.
     *
     * @param path the folder with one subfolder per class
     * @throws DeepNettsException if {@code path} is not a folder
     * @throws IOException if the file can't be written
     */
    public static void createLabelsIndex(String path) throws IOException {
        List<String> labels = labelsFromSubDirectories(path);
        labels.remove("negative"); // dont put negative label if its there
        Collections.sort(labels);
        writeToFile(labels, path + File.separator + LABELS_FILE);
    }

    /**
     * Writes {@code index.txt} in the folder: one line per file in each
     * subfolder, as {@code label/file label}, in random order.
     *
     * @param path the folder with one subfolder per class
     * @return the index file
     * @throws DeepNettsException if {@code path} is not a folder
     * @throws IOException if the file can't be written
     * @implNote Every file is listed, not only images. The order is different
     *           on every run, and the paths use the system's separator, so an
     *           index made on Windows does not load on Linux.
     */
    public static File createImageIndex(String path) throws IOException { // provide a path to train or text dir 
        File rootDir = new File(path);
        if (!rootDir.isDirectory()) throw new DeepNettsException("Specified path must be a directory: "+path);

        File imageIdxFile = new File(path + "/" +IMAGE_IDX_FILE);
        try (PrintWriter pw = new PrintWriter(new BufferedWriter(new FileWriter(imageIdxFile)))) {
            String[] subDirs = rootDir.list();
            List<String> lines = new LinkedList<>();
            for(String classDirName : subDirs){ // these are the class directories
                File classDirFile = new File(path + File.separator + classDirName);
                if (!classDirFile.isDirectory()) continue;
                String label = classDirName;
                
                String[] imageFiles = classDirFile.list();
                for(String imageFile : imageFiles) {
                    lines.add(classDirName + File.separator + imageFile + " " + label);
                }
            }
            
            // shuffle all lines
            Collections.shuffle(lines);
            // and  write them to file
            lines.stream().forEach((line) -> pw.println(line));                        
        }

        return imageIdxFile;
    }
        
    /**
     * Adds copies of images so every class has as many images as the
     * largest one, then shuffles the set.
     *
     * @param imageSet the images; changed in place
     * @param clazzStats the number of images of each class
     * @implNote A class that needs more copies than it has images gets too
     *           many: 4 images next to 10 become 14. Otherwise the first
     *           images are copied, not random ones.
     */
    public static void balanceUpsample(ImageSet imageSet, Map<String, Integer> clazzStats) {
        // izracunaj koliko za koju klasu treba dodati da bi se izbalansiarlo
        // nadji koje klase ima max
        Integer maxClassCount = max(clazzStats);
        
        // zatim za svaku klasu odredi koliko treba dodati
        Map<String, Integer> toAddCount = new HashMap<>();
        clazzStats.entrySet().stream()
                             .forEach(entry -> toAddCount.put(entry.getKey() , maxClassCount - entry.getValue()));
        
        //  zatim za svaku klasu dodaj po onoliko puta koliko ima i to slucajno odabrane predstavnike a najbolje neku koja je mean predstavnik
        toAddCount.entrySet().stream().forEach( (entry) -> {
            String classLabel = entry.getKey();
            Integer count = entry.getValue();
            // get random sample of images of a specified class / za svaku klasu nadji zadati slucajno izabrani broj slika  i ubaci ih onliko puta koliko treba
            List<ExampleImage> sampleImgs = ImageSetUtils.subSet(imageSet, classLabel, count); // count je koliko treba dodati
            // repeat /add these image to image set 
            sampleImgs.forEach((exImg) -> imageSet.add(exImg));                    
        });
        imageSet.shuffle(); // na kraju shuffle ceo data set jos jednom                
    }
    
    private static Integer max(Map<String, Integer> map) {
        Entry<String, Integer> maxEntry = Collections.max(map.entrySet(), (e1, e2) -> e1.getValue().compareTo(e2.getValue()));
        return maxEntry.getValue();
    }   
    
    private static Integer min(Map<String, Integer> map) {
        Entry<String, Integer> minEntry = Collections.min(map.entrySet(), (e1, e2) -> e1.getValue().compareTo(e2.getValue()));
        return minEntry.getValue();
    }       
    
    /**
     * Removes images so every class has as many images as the smallest one,
     * then shuffles the set.
     *
     * @param imageSet the images; changed in place
     * @param clazzStats the number of images of each class
     * @apiNote The first images of each class are removed, not random ones;
     *          shuffle the set first.
     */
    public static void balanceDownsample(ImageSet imageSet, Map<String, Integer> clazzStats) {
        // izracunaj koliko za koju klasu treba dodati da bi se izbalansiarlo
        // nadji koje klase ima min
        Integer minClassCount = min(clazzStats);
        
        // zatim za svaku klasu odredi koliko treba izbaciti
        Map<String, Integer> toRemoveCount = new HashMap<>();
        clazzStats.entrySet().stream()
                             .forEach(entry -> toRemoveCount.put(entry.getKey() , entry.getValue() - minClassCount ));
        
        //  zatim za svaku klasu dodaj po onoliko puta koliko ima i to slucajno odabrane predstavnike a najbolje neku koja je mean predstavnik
        toRemoveCount.entrySet().stream().forEach( (entry) -> {
            String classLabel = entry.getKey();
            Integer removeCount = entry.getValue();
            //remove this number of images of classLabel from data set
            Iterator<ExampleImage> iterator = imageSet.iterator();
            int removed = 0;
            while(iterator.hasNext() && removed < removeCount) { // ali ovaj iterator bas i ne radi sa items??? on je iz osnovn eklase data set
                ExampleImage exImg = iterator.next();
                if (exImg.getLabel().equals(classLabel)) {
                    iterator.remove();
                    removed++;
                }
            }            
        });
        imageSet.shuffle();
    }    

    /**
     * Renames every file in a folder to {@code className_0.jpg},
     * {@code className_1.jpg}, ..., with leading zeros so they sort in order.
     *
     * @param srcPath the folder
     * @param className the new name prefix
     * @throws DeepNettsException if {@code srcPath} is not a folder
     * @throws FileNotFoundException if the folder does not exist
     * @implNote Every file gets the extension {@code .jpg}, whatever its type,
     *           and each rename is printed to standard output.
     */
    public static void renameFilesAsClasses(String srcPath, String className) throws FileNotFoundException {
        File sourceDir = new File(srcPath);

        if (!sourceDir.exists()) throw new FileNotFoundException("Source directory '"+srcPath+"' not found!");
        if (!sourceDir.isDirectory()) throw new DeepNettsException(srcPath + "is not a directory!");

        File files[] = sourceDir.listFiles();

        int z = 1;

        while((Math.pow(10, z) < files.length)) {
            z++;
        }


        for(int i=0; i<files.length; i++) {
            String leadingZeros=getLeadingZeros(i, z);

            if (files[i].renameTo(new File(srcPath+"/"+className+"_"+leadingZeros + i+ ".jpg"))) {   // a sta ako je png - uzmi u obzir tip fajla
                System.out.println("Renamed "+className+"_"+i);
            }
        }
    }

    /**
     * Writes an index with the first {@code samplesPerClass} files of each
     * subfolder. No images are copied.
     *
     * @param srcDir the folder with one subfolder per class
     * @param targetFileName the index file to write
     * @param samplesPerClass the number of files per class; every subfolder
     *        must have at least this many, otherwise the result is unspecified
     * @param useFullPath {@code true} to write full paths
     * @return the index file
     * @throws IOException if the file can't be written
     */
    public static File createSubSampledImageIndex(String srcDir, String targetFileName, int samplesPerClass, boolean useFullPath) throws IOException { // provide a path to train or text dir
      // list all files in all subdirectories and write them into single file
        File imageIdxFile = new File(targetFileName);

        try (PrintWriter pw = new PrintWriter(new BufferedWriter(new FileWriter(imageIdxFile)))) {
            File file = new File(srcDir);
            String[] subDirs = file.list();

            for(String classDirName : subDirs){ // iterate class
                File classDirFile = new File(srcDir+"/"+classDirName);
                if (!classDirFile.isDirectory()) continue;

                String label = classDirName;
                // get label index from labels file

                String[] imageFiles = classDirFile.list();
                for(int i=0; i<samplesPerClass; i++) {  // samplesPerClass
                    String imageFile = imageFiles[i];

                    if (useFullPath)
                        pw.println(srcDir + "/" + classDirName + "/"+imageFile + " " + label);
                    else
                        pw.println(classDirName + "/" + imageFile + " " + label);
                }
            }
        }

        return imageIdxFile;
    }
    
    private static String getLeadingZeros(int i, int z) {
        String leadingZeros = "";
        int digits = (""+i).length();

        int a=0;
        while(a < (z-digits)) {
            leadingZeros += "0";
            a++;
        }

        return leadingZeros;
    }


    /**
     * Returns random subset of specified class label and with specified size.
     * 
     * @param imageSet original data set
     * @param categoryLabel category label of subset items
     * @param subSetSize max number of images to include in subset
     * @return 
     */
    private static List<ExampleImage> subSet(ImageSet imageSet, String categoryLabel, Integer subSetSize) {
       List<ExampleImage> categoryImages = imageSet.getItems().stream()
                                                            .filter((exImg) -> exImg.getLabel().equals(categoryLabel))
                                                            .collect(Collectors.toList());
       
       // ako ima vise slika u data setu nego sto je count vrati count elemenata
       if (subSetSize<categoryImages.size()) return categoryImages.subList(0, subSetSize);
       
       // gde se ovo koristi deluje da ne radi kako treba, ovo je vec puno gore sa svim slikama za tu kaegoriju, mozda samo izbaci random
       int scale = categoryImages.size();
       int addedCount = 0;
       while(addedCount < subSetSize) {
           int rndIdx =(int) (RandomGenerator.getDefault().nextFloat() * scale); // get random index between 0 and number of images
           categoryImages.add(categoryImages.get(rndIdx));
           addedCount++;
       }
       return categoryImages;
    }

}
