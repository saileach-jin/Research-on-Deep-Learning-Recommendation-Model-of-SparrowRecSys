package com.sparrowrecsys.online.util;

import com.sparrowrecsys.online.datamanager.RedisClient;
import com.sparrowrecsys.online.config.ModelConfig;
import redis.clients.jedis.Jedis;
import java.io.File;
import java.util.Scanner;
import java.util.Set;
import java.net.URL;

/**
 * Redis数据迁移工具
 * 将嵌入向量和特征数据从文件系统迁移到Redis存储
 */
public class RedisDataMigrator {
    
    /**
     * 将电影嵌入向量迁移到Redis
     * 数据格式: movieId:embedding_vector_string
     * Redis键格式: i2vEmb:movieId
     */
    public static void migrateMovieEmbeddings(String movieEmbPath) throws Exception {
        migrateEmbeddingsGeneric(movieEmbPath, "i2vEmb");
    }
    
    /**
     * 将用户嵌入向量迁移到Redis
     * 数据格式: userId:embedding_vector_string
     * Redis键格式: uEmb:userId
     */
    public static void migrateUserEmbeddings(String userEmbPath) throws Exception {
        migrateEmbeddingsGeneric(userEmbPath, "uEmb");
    }
    
    /**
     * 通用迁移逻辑，自动识别CSV或冒号格式
     */
    public static void migrateEmbeddingsGeneric(String embPath, String keyPrefix) throws Exception {
        System.out.println("开始迁移 " + keyPrefix + " 向量到Redis...");
        Jedis redisClient = RedisClient.getInstance();
        int migratedCount = 0;
        boolean headerSkipped = false;
        try (Scanner scanner = new Scanner(new File(embPath))) {
            while (scanner.hasNextLine()) {
                String line = scanner.nextLine();
                if (line == null) continue;
                line = line.trim();
                if (line.isEmpty()) continue;
                if (!headerSkipped && (line.toLowerCase().contains("vector") || line.toLowerCase().contains("movieid") || line.toLowerCase().contains("userid"))) {
                    headerSkipped = true;
                    continue;
                }
                String id;
                String embedding;
                if (line.contains(":")) {
                    String[] parts = line.split(":", 2);
                    if (parts.length != 2) continue;
                    id = parts[0].trim();
                    embedding = parts[1].trim();
                } else if (line.contains(",")) {
                    String[] parts = line.split(",", 2);
                    if (parts.length != 2) continue;
                    id = parts[0].trim();
                    embedding = parts[1].trim();
                } else {
                    continue;
                }
                if (id.isEmpty() || embedding.isEmpty()) continue;
                String redisKey = keyPrefix + ":" + id;
                redisClient.set(redisKey, embedding);
                migratedCount++;
                if (migratedCount % 100 == 0) {
                    System.out.println("已迁移 " + migratedCount + " 个向量");
                }
            }
        }
        System.out.println("迁移完成！总共迁移了 " + migratedCount + " 个 " + keyPrefix + " 向量");
    }
    
    /**
     * 清除Redis中的嵌入向量数据
     */
    public static void clearRedisData() throws Exception {
        System.out.println("清除Redis中的嵌入向量数据...");
        Jedis redisClient = RedisClient.getInstance();
        
        // 清除电影嵌入向量
        Set<String> movieEmbKeys = redisClient.keys("i2vEmb:*");
        for (String key : movieEmbKeys) {
            redisClient.del(key);
        }
        
        // 清除用户嵌入向量
        Set<String> userEmbKeys = redisClient.keys("uEmb:*");
        for (String key : userEmbKeys) {
            redisClient.del(key);
        }
        
        System.out.println("Redis数据清除完成！");
    }
    
    /**
     * 检查Redis中的数据统计
     */
    public static void checkRedisDataStats() throws Exception {
        Jedis redisClient = RedisClient.getInstance();
        
        Set<String> movieEmbKeys = redisClient.keys("i2vEmb:*");
        Set<String> userEmbKeys = redisClient.keys("uEmb:*");
        
        System.out.println("Redis数据统计:");
        System.out.println("电影嵌入向量数量: " + movieEmbKeys.size());
        System.out.println("用户嵌入向量数量: " + userEmbKeys.size());
        
        // 测试读取一个示例
        if (!movieEmbKeys.isEmpty()) {
            String sampleKey = movieEmbKeys.iterator().next();
            String sampleValue = redisClient.get(sampleKey);
            System.out.println("示例电影嵌入向量: " + sampleKey + " -> " + 
                               sampleValue.substring(0, Math.min(50, sampleValue.length())) + "...");
        }
        
        if (!userEmbKeys.isEmpty()) {
            String sampleKey = userEmbKeys.iterator().next();
            String sampleValue = redisClient.get(sampleKey);
            System.out.println("示例用户嵌入向量: " + sampleKey + " -> " + 
                               sampleValue.substring(0, Math.min(50, sampleValue.length())) + "...");
        }
    }
    
    /**
     * 按前缀统计Redis中的数据
     */
    public static void checkRedisDataStatsByPrefix(String moviePrefix, String userPrefix) throws Exception {
        Jedis redisClient = RedisClient.getInstance();
        if (moviePrefix == null || moviePrefix.trim().isEmpty()) moviePrefix = "i2vEmb:";
        if (userPrefix == null || userPrefix.trim().isEmpty()) userPrefix = "uEmb:";
        Set<String> movieEmbKeys = redisClient.keys(moviePrefix + "*");
        Set<String> userEmbKeys = redisClient.keys(userPrefix + "*");
        System.out.println("Redis数据统计(按前缀):");
        System.out.println("电影前缀: " + moviePrefix + " -> 数量: " + movieEmbKeys.size());
        System.out.println("用户前缀: " + userPrefix + " -> 数量: " + userEmbKeys.size());
    }
    
    /**
     * 迁移所有模型版本到版本化前缀
     */
    public static void migrateAllModelsWithVersionPrefixes() throws Exception {
        URL modelRoot = RedisDataMigrator.class.getResource("/webroot/modeldata/");
        if (modelRoot == null) {
            throw new IllegalStateException("无法定位/webroot/modeldata/目录");
        }
        String rootPath = modelRoot.getPath();
        for (ModelConfig.ModelVersion v : ModelConfig.getAllModelVersions()) {
            String itemFile = v.getItemEmbFile();
            String userFile = v.getUserEmbFile();
            String itemPath = rootPath + itemFile;
            String userPath = rootPath + userFile;
            String moviePrefix = "i2vEmb:" + v.name() + ":";
            String userPrefix = "uEmb:" + v.name() + ":";
            System.out.println("迁移版本 " + v.name() + " -> " + itemFile + " / " + userFile);
            migrateEmbeddingsGeneric(itemPath, moviePrefix);
            migrateEmbeddingsGeneric(userPath, userPrefix);
        }
        System.out.println("✅ 所有模型版本迁移完成");
    }
    
    public static void main(String[] args) {
        try {
            String movieEmbPath = "src/main/resources/webroot/modeldata/item2vecEmb.csv";
            String userEmbPath = "src/main/resources/webroot/modeldata/userEmb.csv";
            String moviePrefix = "i2vEmb";
            String userPrefix = "uEmb";
            
            System.out.println("=== Redis数据迁移工具 ===");
            
            if (args.length > 0 && "clear".equals(args[0])) {
                clearRedisData();
                return;
            }
            
            if (args.length > 0 && "stats".equals(args[0])) {
                String customMoviePrefix = null;
                String customUserPrefix = null;
                for (int i = 0; i < args.length - 1; i++) {
                    if ("--movie-prefix".equals(args[i])) {
                        customMoviePrefix = args[i + 1];
                    } else if ("--user-prefix".equals(args[i])) {
                        customUserPrefix = args[i + 1];
                    }
                }
                if (customMoviePrefix != null || customUserPrefix != null) {
                    checkRedisDataStatsByPrefix(customMoviePrefix, customUserPrefix);
                } else {
                    checkRedisDataStats();
                }
                return;
            }
            
            if (args.length > 0 && "migrate-all".equals(args[0])) {
                migrateAllModelsWithVersionPrefixes();
                return;
            }
            
            for (int i = 0; i < args.length - 1; i++) {
                if ("--movie".equals(args[i])) {
                    movieEmbPath = args[i + 1];
                } else if ("--user".equals(args[i])) {
                    userEmbPath = args[i + 1];
                } else if ("--movie-prefix".equals(args[i])) {
                    moviePrefix = args[i + 1];
                } else if ("--user-prefix".equals(args[i])) {
                    userPrefix = args[i + 1];
                }
            }
            
            // 测试Redis连接
            System.out.println("测试Redis连接...");
            Jedis redisClient = RedisClient.getInstance();
            redisClient.set("test", "migration_test");
            String testResult = redisClient.get("test");
            if ("migration_test".equals(testResult)) {
                System.out.println("✅ Redis连接正常");
                redisClient.del("test");
            } else {
                System.out.println("❌ Redis连接失败");
                return;
            }
            
            // 执行数据迁移
            migrateEmbeddingsGeneric(movieEmbPath, moviePrefix);
            migrateEmbeddingsGeneric(userEmbPath, userPrefix);
            
            // 显示统计信息
            System.out.println("\n=== 迁移完成统计 ===");
            checkRedisDataStats();
            
            System.out.println("\n✅ 数据迁移完成！现在可以修改Config.java启用Redis数据源");
            
        } catch (Exception e) {
            System.err.println("数据迁移失败: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
