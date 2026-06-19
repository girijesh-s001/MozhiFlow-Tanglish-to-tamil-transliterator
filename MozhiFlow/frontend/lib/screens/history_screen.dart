import 'package:flutter/material';
import 'package:mozhiflow/services/api_service.dart';

class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  List<dynamic> _history = [];
  List<dynamic> _filteredHistory = [];
  bool _isLoading = true;
  String _searchQuery = '';
  final _searchController = TextEditingController();

  @override
  void initState() {
    super.initState();
    _fetchHistory();
  }

  Future<void> _fetchHistory() async {
    setState(() {
      _isLoading = true;
    });
    try {
      final data = await ApiService.getHistory();
      setState(() {
        _history = data;
        _filterHistory(_searchQuery);
        _isLoading = false;
      });
    } catch (e) {
      setState(() {
        _isLoading = false;
      });
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Failed to load history: $e')),
        );
      }
    }
  }

  void _filterHistory(String query) {
    setState(() {
      _searchQuery = query;
      if (query.isEmpty) {
        _filteredHistory = _history;
      } else {
        _filteredHistory = _history.where((item) {
          final input = (item['input_tanglish'] ?? '').toString().toLowerCase();
          final output = (item['output_tamil'] ?? '').toString().toLowerCase();
          final filename = (item['original_image_name'] ?? '').toString().toLowerCase();
          return input.contains(query.toLowerCase()) || 
                 output.contains(query.toLowerCase()) ||
                 filename.contains(query.toLowerCase());
        }).toList();
      }
    });
  }

  Future<void> _deleteItem(int id) async {
    final success = await ApiService.deleteHistoryItem(id);
    if (success) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('History item deleted')),
        );
      }
      _fetchHistory();
    } else {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Failed to delete item')),
        );
      }
    }
  }

  Future<void> _clearAll() async {
    final confirm = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        backgroundColor: const Color(0xFF161D31),
        title: const Text('Clear All History', style: TextStyle(color: Colors.white)),
        content: const Text('Are you sure you want to delete all conversion history? This cannot be undone.', style: TextStyle(color: Colors.grey)),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Cancel', style: TextStyle(color: Colors.grey)),
          ),
          TextButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Clear All', style: TextStyle(color: Colors.redAccent)),
          ),
        ],
      ),
    );

    if (confirm == true) {
      final success = await ApiService.clearHistory();
      if (success) {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('History cleared')),
          );
        }
        _fetchHistory();
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF0B0F19),
      appBar: AppBar(
        title: const Text('Conversion History', style: TextStyle(color: Colors.white)),
        backgroundColor: const Color(0xFF161D31),
        leading: IconButton(
          icon: const Icon(Icons.arrow_back, color: Colors.white),
          onPressed: () => Navigator.pop(context),
        ),
        actions: [
          if (_history.isNotEmpty)
            IconButton(
              icon: const Icon(Icons.delete_sweep, color: Colors.redAccent),
              tooltip: 'Clear all history',
              onPressed: _clearAll,
            ),
        ],
      ),
      body: Column(
        children: [
          // Search input
          Padding(
            padding: const EdgeInsets.all(16.0),
            key: const ValueKey('searchContainer'),
            child: TextField(
              controller: _searchController,
              onChanged: _filterHistory,
              style: const TextStyle(color: Colors.white),
              decoration: InputDecoration(
                hintText: 'Search history...',
                hintStyle: TextStyle(color: Colors.white.withOpacity(0.3)),
                prefixIcon: const Icon(Icons.search, color: Colors.grey),
                suffixIcon: _searchQuery.isNotEmpty 
                  ? IconButton(
                      icon: const Icon(Icons.clear, color: Colors.grey),
                      onPressed: () {
                        _searchController.clear();
                        _filterHistory('');
                      },
                    ) 
                  : null,
                filled: true,
                fillColor: const Color(0xFF161D31),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(12),
                  borderSide: BorderSide.none,
                ),
              ),
            ),
          ),

          Expanded(
            child: _isLoading
                ? const Center(child: CircularProgressIndicator(color: Colors.indigo))
                : _filteredHistory.isEmpty
                    ? Center(
                        child: Text(
                          _history.isEmpty ? 'No translation history yet' : 'No matching items found',
                          style: const TextStyle(color: Colors.grey),
                        ),
                      )
                    : ListView.builder(
                        padding: const EdgeInsets.symmetric(horizontal: 16),
                        itemCount: _filteredHistory.length,
                        itemBuilder: (context, index) {
                          final item = _filteredHistory[index];
                          final id = item['id'] as int;
                          final isImage = item['original_image_name'] != null;
                          final fileText = isImage ? 'Image: ${item['original_image_name']}' : 'Typed Text';
                          
                          // Format timestamp display
                          String timeStr = '';
                          try {
                            final parsedDate = DateTime.parse(item['timestamp']);
                            timeStr = '${parsedDate.day}/${parsedDate.month}/${parsedDate.year} ${parsedDate.hour}:${parsedDate.minute.toString().padLeft(2, '0')}';
                          } catch (e) {
                            timeStr = item['timestamp'] ?? '';
                          }

                          return Card(
                            color: const Color(0xFF161D31),
                            margin: const EdgeInsets.only(bottom: 12),
                            shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                            child: Padding(
                              padding: const EdgeInsets.all(16.0),
                              child: Stack(
                                children: [
                                  Column(
                                    crossAxisAlignment: CrossAxisAlignment.start,
                                    children: [
                                      Row(
                                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                                        children: [
                                          Text(
                                            fileText,
                                            style: const TextStyle(color: Colors.purpleAccent, fontSize: 11, fontWeight: FontWeight.bold),
                                          ),
                                          Padding(
                                            padding: const EdgeInsets.only(right: 24.0),
                                            child: Text(
                                              timeStr,
                                              style: const TextStyle(color: Colors.grey, fontSize: 10),
                                            ),
                                          ),
                                        ],
                                      ),
                                      const SizedBox(height: 8),
                                      Text(
                                        item['input_tanglish'] ?? '',
                                        style: TextStyle(color: Colors.white.withOpacity(0.6), fontSize: 13),
                                      ),
                                      const SizedBox(height: 6),
                                      Text(
                                        item['output_tamil'] ?? '',
                                        style: const TextStyle(color: Colors.emerald, fontSize: 16, fontWeight: FontWeight.bold),
                                      ),
                                    ],
                                  ),
                                  Positioned(
                                    top: -8,
                                    right: -8,
                                    child: IconButton(
                                      icon: const Icon(Icons.delete_outline, color: Colors.redAccent, size: 20),
                                      onPressed: () => _deleteItem(id),
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          );
                        },
                      ),
          ),
        ],
      ),
    );
  }
}
