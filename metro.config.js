const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// บอก Metro ให้จัดการไฟล์ .bin
config.resolver.assetExts.push('bin');

module.exports = config;
