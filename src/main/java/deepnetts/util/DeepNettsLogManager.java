package deepnetts.util;

import deepnetts.core.DeepNetts;
import static deepnetts.core.DeepNetts.LOGGER;
import java.io.IOException;
import java.util.logging.ConsoleHandler;
import java.util.logging.FileHandler;
import java.util.logging.Formatter;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

/**
 * Adds a log file to the Deep Netts logger.
 *
 * <pre>{@code
 * DeepNettsLogManager logs = new DeepNettsLogManager();
 * logs.setFileHandler("training.log");
 * }</pre>
 *
 * @implNote Loading this class adds a second console handler to the
 *           logger, so each message is printed twice.
 * @since 4.0.0
 */
public class DeepNettsLogManager {

    /**
     * The Deep Netts logger; the same as
     * {@link deepnetts.core.DeepNetts#LOGGER}.
     */
    public static final Logger LOGGER = Logger.getLogger(DeepNetts.class.getName());   
    private FileHandler fileHandler;
    
    private static final Formatter formatter = new Formatter() {
                @Override
                public String format(LogRecord record) {
                    StringBuilder sb= new StringBuilder();
                    sb.append(record.getMessage()).append(System.lineSeparator());
                    return sb.toString();
                }
            };    
    
    static {
        LOGGER.setUseParentHandlers(false);
        ConsoleHandler consoleHandler = new ConsoleHandler();
        consoleHandler.setFormatter(formatter);
        
        LOGGER.addHandler(consoleHandler);
        //DeepNettsLogManager logManager= new DeepNettsLogManager();
        //logManager.setFileHandler("logs/deepnetts_training.log");
                
//        Handler[] handlers = LOGGER.getHandlers(); // zasto nema handlera?
//        for(Handler hnd: handlers) {
//            hnd.setFormatter(formatter);
//        }
    }    
    
    /**
     * Also writes log messages to a file, one message per line.
     *
     * @param fileName the file; overwritten if it exists
     * @return the new handler, or {@code null} if the file can't be opened
     *         (the error is logged)
     */
    public FileHandler setFileHandler(String fileName) {
        try {
            fileHandler = new FileHandler(fileName);
            fileHandler.setFormatter(formatter);
            LOGGER.addHandler(fileHandler);
            return fileHandler;
        } catch (IOException ex) {
            Logger.getLogger(DeepNettsLogManager.class.getName()).log(Level.SEVERE, null, ex);
        } catch (SecurityException ex) {
            Logger.getLogger(DeepNettsLogManager.class.getName()).log(Level.SEVERE, null, ex);
        }
        return null;
    }
    
    /**
     * Stops sending log messages to a handler.
     *
     * @param handler the handler
     * @apiNote This does not close the handler; call its {@code close()}
     *          to release a log file.
     */
    public void removeHandler(Handler handler) {
        LOGGER.removeHandler(handler);        
    }
    
    /**
     * Returns the last handler made by {@link #setFileHandler}.
     *
     * @return the handler, or {@code null} if none
     */
    public FileHandler getFileHandler() {
        return fileHandler;
    }
    
    // kako zatvortiti handler - flush, close na get fileHandler
    
}
